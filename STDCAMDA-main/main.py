import argparse
import torch
import numpy as np
import torch.nn as nn
from scipy.linalg import fractional_matrix_power
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, DataLoader
import scipy.sparse as sp
import pandas as pd
from tqdm import tqdm
import multiprocessing as mp
from itertools import repeat
from torch.distributions import Categorical

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


from model.Model import model
subgraph_weights = None

def topology_guided_propagation(fea, adj, alpha=0.8):
    row_sum = adj.sum(dim=1)
    row_sum = torch.where(row_sum == 0, torch.ones_like(row_sum), row_sum)
    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(row_sum + 1e-6))
    adj_norm = torch.mm(torch.mm(D_inv_sqrt.to(device), adj), D_inv_sqrt.to(device))
    fea_prop = torch.mm(adj_norm, fea)
    return alpha * fea + (1 - alpha) * fea_prop


def load_data():
    print("\n" + "=" * 40)
    print("📥 数据加载与验证阶段")
    print("=" * 40)

    with tqdm(total=3, desc="加载数据文件") as pbar:
        mm_df = pd.read_csv(
            r"microbe_similarity_fusion_matrix.csv",
            index_col=0
        ).values.astype(np.float32)
        mm_tensor = torch.tensor(mm_df).float()
        pbar.update(1)

        dd_df = pd.read_csv(
            r"disease_similarity_fusion_matrix.csv",
            index_col=0
        ).values.astype(np.float32)
        dd_tensor = torch.tensor(dd_df).float()
        pbar.update(1)

        md_df = pd.read_csv(
            r"mircobe_disease_association_matrix.csv",
            index_col=0
        ).values.astype(np.float32)
        md_tensor = torch.tensor(md_df).float()
        pbar.update(1)
    return mm_tensor.to(device), dd_tensor.to(device), md_tensor.to(device)


def construct_fea_adj(mm, dd, md):
    microbe_weight = torch.mm(mm, md)
    disease_weight = torch.mm(md, dd.T)
    md_weighted = (microbe_weight + disease_weight) / 2.0
    md_weighted = md_weighted / (torch.norm(md_weighted, p=2) + 1e-6)

    mm_threshold = mm.mean()
    dd_threshold = dd.mean()
    adj = torch.cat([
        torch.cat([(mm > mm_threshold).float(), md_weighted], dim=1),
        torch.cat([md_weighted.T, (dd > dd_threshold).float()], dim=1)
    ], dim=0)

    row_sum = adj.sum(1)
    row_sum = torch.where(row_sum == 0, torch.ones_like(row_sum).to(device), row_sum)
    D_inv_sqrt = torch.diag(1.0 / torch.sqrt(row_sum + 1e-6)).to(device)
    adj_normalized = torch.mm(torch.mm(D_inv_sqrt, adj), D_inv_sqrt)

    mm_normalized = (mm - mm.mean()) / (mm.std() + 1e-6)
    dd_normalized = (dd - dd.mean()) / (dd.std() + 1e-6)
    fea = torch.cat([
        torch.cat([mm_normalized, md], dim=1),
        torch.cat([md.T, dd_normalized], dim=1)
    ], dim=0)

    fea = topology_guided_propagation(fea, adj_normalized)
    return fea, adj_normalized


class CPUDataset(Dataset):


    def __init__(self, indices, md):
        self.indices = indices.cpu()
        self.md = md.cpu()

    def __getitem__(self, idx):
        x, y = self.indices[idx]
        x = int(x)
        y = int(y)
        x = max(0, min(x, self.md.shape[0] - 1))
        y = max(0, min(y, self.md.shape[1] - 1))
        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long),
            torch.tensor(self.md[x, y].item(), dtype=torch.long)
        )

    def __len__(self):
        return len(self.indices)
def pagerank_scipy(adj_matrix, max_iter=100, tol=1e-6):

    n = adj_matrix.shape[0]
    row_sum = np.asarray(adj_matrix.sum(axis=1)).flatten()
    row_sum[row_sum == 0] = 1
    values = 1.0 / row_sum
    M = adj_matrix.multiply(values).T.tocsr()

    pr = np.ones(n) / n
    damping = 0.85

    for _ in range(max_iter):
        pr_new = M.dot(pr) * damping + (1 - damping) / n
        delta = np.abs(pr_new - pr).sum()
        if delta < tol:
            break
        pr = pr_new

    return dict(zip(range(n), pr / pr.max()))


def process_node(args):
    node, G_sparse, max_nodes, alpha, beta = args
    row = G_sparse.getrow(node)
    neighbors = row.indices[row.data > 0]

    if len(neighbors) > max_nodes:
        sorted_idx = np.argsort(-row.data)[:max_nodes]
        neighbors = neighbors[sorted_idx]

    sub_nodes = np.unique(np.append(neighbors, node))
    sg_adj = G_sparse[sub_nodes, :][:, sub_nodes]

    n_nodes = sg_adj.shape[0]
    if n_nodes < 2:
        return node, sub_nodes, 0.0

    sg_dense = sg_adj.toarray()

    possible_edges = n_nodes * (n_nodes - 1) / 2
    actual_edges = np.triu(sg_dense, k=1).sum()
    density = actual_edges / possible_edges if possible_edges > 0 else 0

    try:
        pr_scores = pagerank_scipy(sg_adj)
        centrality = pr_scores.get(node, 0)
    except:
        centrality = 0

    edge_weights = sg_dense[sg_dense > 0]
    if len(edge_weights) > 0:
        prob = edge_weights / edge_weights.sum()
        entropy = -np.sum(prob * np.log(prob + 1e-9))
        max_entropy = np.log(len(edge_weights))
        entropy_norm = entropy / max_entropy if max_entropy > 0 else 0
    else:
        entropy_norm = 0

    weight = alpha[0] * density + alpha[1] * centrality + alpha[2] * (1 - entropy_norm)
    decay = np.exp(-beta * (n_nodes / max_nodes))
    final_weight = weight * decay

    return node, sub_nodes, final_weight


def enhanced_topology_integration(orig_adj, sub_adj, alpha=0.7):
    def normalize(adj, mode):
        if mode == 'symmetric':
            row_sum = adj.sum(1)
            D_inv_sqrt = torch.diag(1.0 / torch.sqrt(row_sum + 1e-6)).to(device)
            return D_inv_sqrt @ adj @ D_inv_sqrt
        elif mode == 'scaled':
            return adj / (adj.max() + 1e-6)

    orig_adj = normalize(orig_adj, 'symmetric')
    sub_adj = normalize(sub_adj, 'scaled')
    enhanced_adj = alpha * orig_adj + (1 - alpha) * sub_adj
    gate = torch.sigmoid(0.5 * (orig_adj + sub_adj))
    enhanced_adj = gate * enhanced_adj + (1 - gate) * orig_adj
    row_sum = enhanced_adj.sum(1, keepdim=True)
    col_sum = enhanced_adj.sum(0, keepdim=True)
    enhanced_adj = enhanced_adj / torch.sqrt(row_sum * col_sum + 1e-6)
    enhanced_adj = enhanced_adj * (enhanced_adj > 0.1).float()
    return enhanced_adj

def optimize_subgraph_processing(adj, alpha=(0.4, 0.4, 0.2), beta=0.5, max_nodes=300):
    global subgraph_weights
    print("\n" + "=" * 40)
    print("🌐 优化版子图处理阶段")

    # 原始处理逻辑保持不变
    adj_sparse = adj.to_sparse_coo().coalesce()
    indices = adj_sparse.indices().cpu().numpy()
    values = adj_sparse.values().cpu().numpy()
    G_sparse = sp.csr_matrix((values, indices), shape=adj.shape)

    with mp.Pool(processes=2) as pool:
        args = zip(range(adj.shape[0]), repeat(G_sparse), repeat(max_nodes), repeat(alpha), repeat(beta))
        results = list(tqdm(pool.imap(process_node, args, chunksize=100), total=adj.shape[0], desc="生成子图拓扑"))

    new_adj = torch.zeros_like(adj).to(device)
    for node, nodes, weight in tqdm(results, desc="组装权重矩阵"):
        valid_nodes = [n for n in nodes if n < new_adj.shape[1]]
        if valid_nodes:
            distances = np.abs(np.array(valid_nodes) - node)
            weights = weight * np.exp(-(distances ** 2) / (2 * (len(valid_nodes) ** 2)))
            new_adj[node, valid_nodes] = torch.tensor(weights).float().to(device)

    subgraph_weights = new_adj.clone()

    weight_matrix = new_adj / (new_adj.sum(1, keepdim=True) + 1e-6)
    enhanced_adj = enhanced_topology_integration(orig_adj=adj.float(), sub_adj=weight_matrix, alpha=0.7)
    weight_np = enhanced_adj.cpu().numpy()
    row_sum = np.maximum(weight_np.sum(1), 1e-6)
    D_inv_sqrt = fractional_matrix_power(np.diag(row_sum), -0.5)
    adj_final = torch.FloatTensor(D_inv_sqrt @ weight_np @ D_inv_sqrt).to(device)
    return adj_final



def train(model, train_loader, test_loader, fea, adj, epoch, learn_rate, fold):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learn_rate)
    criterion = nn.CrossEntropyLoss()

    best_aupr = 0.0
    best_auc = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_acc = 0.0
    best_f1 = 0.0

    with tqdm(total=epoch, desc="训练进度", unit="epoch") as epoch_pbar:
        for epoch_idx in range(epoch):
            model.train()
            total_loss = 0.0

            with tqdm(train_loader, desc=f"Epoch {epoch_idx + 1}", leave=False) as batch_pbar:
                for batch_idx, (x1, x2, y) in enumerate(batch_pbar):
                    x1, x2, y = x1.to(device), x2.to(device), y.to(device)
                    outputs = model(x1, x2, adj, fea)
                    loss = criterion(outputs, y)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    batch_pbar.set_postfix({'loss': f"{loss.item():.4f}"})

            current_auc, current_aupr, current_precision, current_recall, current_acc, current_f1 = evaluate(model,
                                                                                                             test_loader,
                                                                                                             adj, fea)

            if current_aupr > best_aupr:
                best_aupr = current_aupr
                best_auc = current_auc
                best_precision = current_precision
                best_recall = current_recall
                best_acc = current_acc
                best_f1 = current_f1
                torch.save(model.state_dict(), f"best_model_fold_{fold}.pth")

            epoch_pbar.set_postfix({
                'epoch_loss': f"{total_loss / len(train_loader):.4f}",
                'best_auc': f"{best_auc:.4f}",
                'best_aupr': f"{best_aupr:.4f}"
            })
            epoch_pbar.update(1)
    return (best_auc, best_aupr, best_precision, best_recall, best_acc, best_f1)

def evaluate(model, test_loader, adj, fea):
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for x1, x2, y in test_loader:
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            outputs = model(x1, x2, adj, fea)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs[:, 1].cpu())
            all_labels.append(y.cpu())

    y_pred = torch.cat(all_probs).numpy()
    y_true = torch.cat(all_labels).numpy()
    y_pred_binary = (y_pred >= 0.5).astype(int)

    if len(np.unique(y_true)) < 2:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    try:
        auc = metrics.roc_auc_score(y_true, y_pred)
        aupr = metrics.average_precision_score(y_true, y_pred)
        precision = metrics.precision_score(y_true, y_pred_binary)
        recall = metrics.recall_score(y_true, y_pred_binary)
        acc = metrics.accuracy_score(y_true, y_pred_binary)
        f1 = metrics.f1_score(y_true, y_pred_binary)
    except:
        auc, aupr, precision, recall, acc, f1 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    return (auc, aupr, precision, recall, acc, f1)


def subgraph_aware_negative_sampling(pos_indices, md_shape, num_neg=1):
    global subgraph_weights
    neg_indices = []
    pos_set = set((x.item(), y.item()) for x, y in pos_indices)

    for (x, y) in pos_indices.cpu().numpy():
        try:
            microbe_weights = subgraph_weights[x, :md_shape[1]].cpu()

            mask = torch.zeros(md_shape[1], dtype=torch.float32)
            for disease in range(md_shape[1]):
                if (x, disease) not in pos_set:
                    mask[disease] = 1.0

            if mask.sum() == 0:
                continue

            prob_dist = microbe_weights * mask
            prob_dist = prob_dist / (prob_dist.sum() + 1e-6)

            if prob_dist.sum() > 0:

                dist = Categorical(probs=prob_dist)
                sampled_y = dist.sample((num_neg,))
                valid_samples = [y for y in sampled_y.tolist() if (x, y) not in pos_set]
                if valid_samples:
                    neg_indices.append(torch.tensor([[x] * len(valid_samples), valid_samples]).T)
            else:
                candidates = [d for d in range(md_shape[1]) if (x, d) not in pos_set]
                if candidates:
                    sampled_y = np.random.choice(candidates, num_neg)
                    neg_indices.append(torch.tensor([[x] * num_neg, sampled_y]).T)
        except Exception as e:
            print(f"采样异常: {str(e)}")
            continue

    return torch.cat(neg_indices) if neg_indices else torch.LongTensor([])


def run_model(args):
    global subgraph_weights
    print("\n" + "=" * 40)
    print("🚀 程序启动 - 五折交叉验证")

    mm, dd, md = load_data()
    fea, adj = construct_fea_adj(mm, dd, md)
    new_adj = optimize_subgraph_processing(adj, alpha=args.alpha, beta=args.beta, max_nodes=args.max_nodes)

    pos_indices = torch.argwhere(md.cpu() != 0)
    print(f"正样本数量: {len(pos_indices)}")

    with tqdm(total=len(pos_indices), desc="动态负样本生成") as pbar:
        neg_indices = subgraph_aware_negative_sampling(pos_indices, md.shape, num_neg=1)
        pbar.update(len(pos_indices))

    if len(neg_indices) < len(pos_indices):
        additional_needed = len(pos_indices) - len(neg_indices)
        additional_neg = []
        pos_set = set((x.item(), y.item()) for x, y in pos_indices)
        while len(additional_neg) < additional_needed:
            x = np.random.randint(0, md.shape[0])
            y = np.random.randint(0, md.shape[1])
            if (x, y) not in pos_set:
                additional_neg.append(torch.tensor([x, y]))
        neg_indices = torch.cat([neg_indices, torch.stack(additional_neg[:additional_needed])])

    all_indices = torch.cat([pos_indices.cpu(), neg_indices.cpu()])
    labels = torch.cat([torch.ones(len(pos_indices)), torch.zeros(len(neg_indices))])

    X = all_indices.numpy()
    y = labels.numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"\n{'=' * 40}")
        print(f"🚀 开始第 {fold + 1}/5 折训练")
        print(f"{'=' * 40}")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_dataset = CPUDataset(torch.tensor(X_train), md.cpu())
        test_dataset = CPUDataset(torch.tensor(X_test), md.cpu())

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.train_bt,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.test_bt,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        # 初始化模型
        net = model(args.input_dim, args.hidden_dim, args.output_dim, args.dropout).to(device)
        print(f"\n第 {fold + 1} 折模型结构:")
        print(net)

        fold_auc, fold_aupr, fold_precision, fold_recall, fold_acc, fold_f1 = train(
            net, train_loader, test_loader, fea, new_adj, args.epoch, args.lr, fold + 1
        )
        fold_results.append({
            'fold': fold + 1,
            'auc': fold_auc,
            'aupr': fold_aupr,
            'precision': fold_precision,
            'recall': fold_recall,
            'acc': fold_acc,
            'f1': fold_f1
        })

    print("\n\n" + "=" * 40)
    print("🎯 五折交叉验证结果汇总:")

    metrics_avg = {
        'auc': np.mean([res['auc'] for res in fold_results]),
        'aupr': np.mean([res['aupr'] for res in fold_results]),
        'precision': np.mean([res['precision'] for res in fold_results]),
        'recall': np.mean([res['recall'] for res in fold_results]),
        'acc': np.mean([res['acc'] for res in fold_results]),
        'f1': np.mean([res['f1'] for res in fold_results])
    }
    metrics_std = {
        'auc': np.std([res['auc'] for res in fold_results]),
        'aupr': np.std([res['aupr'] for res in fold_results]),
        'precision': np.std([res['precision'] for res in fold_results]),
        'recall': np.std([res['recall'] for res in fold_results]),
        'acc': np.std([res['acc'] for res in fold_results]),
        'f1': np.std([res['f1'] for res in fold_results])
    }

    for res in fold_results:
        print(
            f"Fold {res['fold']}: "
            f"AUC={res['auc']:.4f}, AUPR={res['aupr']:.4f}, "
            f"Precision={res['precision']:.4f}, Recall={res['recall']:.4f}, "
            f"ACC={res['acc']:.4f}, F1={res['f1']:.4f}"
        )

    print(f"\n平均性能:")
    print(f"AUC:     {metrics_avg['auc']:.4f} ± {metrics_std['auc']:.4f}")
    print(f"AUPR:    {metrics_avg['aupr']:.4f} ± {metrics_std['aupr']:.4f}")
    print(f"Precision: {metrics_avg['precision']:.4f} ± {metrics_std['precision']:.4f}")
    print(f"Recall:  {metrics_avg['recall']:.4f} ± {metrics_std['recall']:.4f}")
    print(f"ACC:     {metrics_avg['acc']:.4f} ± {metrics_std['acc']:.4f}")
    print(f"F1:      {metrics_avg['f1']:.4f} ± {metrics_std['f1']:.4f}")

if __name__ == "__main__":
    mp.freeze_support()
    parser = argparse.ArgumentParser(description="STDCAMDA-5Fold")

    parser.add_argument('--epoch', type=int, default=150)
    parser.add_argument('--input_dim', type=int, default=1939)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--output_dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--train_bt', type=int, default=128)
    parser.add_argument('--test_bt', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--alpha', type=float, nargs=3, default=[0.4, 0.4, 0.2])
    parser.add_argument('--beta', type=float, default=0.5)
    parser.add_argument('--max_nodes', type=int, default=300)
    args = parser.parse_args()

    run_model(args)