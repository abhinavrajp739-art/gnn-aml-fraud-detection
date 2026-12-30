
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

# 1. Reproducibility & GPU check
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Generate Synthetic AML Transaction Graph
def generate_aml_graph(num_nodes=4000, fraud_ratio=0.05):
    num_fraud = int(num_nodes * fraud_ratio)
    y = np.zeros(num_nodes, dtype=np.int64)
    fraud_indices = np.random.choice(num_nodes, num_fraud, replace=False)
    y[fraud_indices] = 1

    # Node features: [tx_count, avg_amount, std_amount, in_out_ratio, active_hours, country_risk]
    x = np.random.normal(loc=0.0, scale=1.0, size=(num_nodes, 6)).astype(np.float32)
    # Fraud accounts have subtle feature shifts (hard for MLP alone)
    x[fraud_indices, 0] += 0.6
    x[fraud_indices, 5] += 0.7

    edges_src, edges_dst = [], []
    # Random normal background transactions
    for _ in range(num_nodes * 4):
        u, v = np.random.randint(0, num_nodes, size=2)
        if u != v:
            edges_src.append(u)
            edges_dst.append(v)

    # Inject AML layering rings among fraud nodes
    fraud_list = list(fraud_indices)
    np.random.shuffle(fraud_list)
    for i in range(0, len(fraud_list) - 4, 5):
        ring = fraud_list[i:i+5]
        for j in range(5):
            edges_src.append(ring[j])
            edges_dst.append(ring[(j + 1) % 5])

    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    x = torch.tensor(x, dtype=torch.float)
    y = torch.tensor(y, dtype=torch.long)

    # Train / Val / Test split (70% / 15% / 15%)
    perm = torch.randperm(num_nodes)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[perm[:int(0.7 * num_nodes)]] = True
    val_mask[perm[int(0.7 * num_nodes):int(0.85 * num_nodes)]] = True
    test_mask[perm[int(0.85 * num_nodes):]] = True

    return Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

data = generate_aml_graph().to(device)
print(f"Nodes: {data.num_nodes} | Edges: {data.num_edges} | Fraud nodes: {int(data.y.sum())}")

# 3. Models: MLP Baseline vs GraphSAGE
class MLP(torch.nn.Module):
    def __init__(self, in_ch, hidden_ch):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_ch, hidden_ch)
        self.fc2 = torch.nn.Linear(hidden_ch, 2)
    def forward(self, x, edge_index=None):
        h = F.relu(self.fc1(x))
        h = F.dropout(h, p=0.3, training=self.training)
        return self.fc2(h)

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_ch, hidden_ch):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hidden_ch)
        self.conv2 = SAGEConv(hidden_ch, 2)
    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=0.3, training=self.training)
        return self.conv2(h, edge_index)

# Handle class imbalance with weighted loss
num_pos = int(data.y[data.train_mask].sum())
num_neg = int(data.train_mask.sum()) - num_pos
class_weights = torch.tensor([1.0, num_neg / max(num_pos, 1)], device=device)

def train_and_eval(name, model, epochs=120):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=class_weights)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(data.x, data.edge_index), dim=1)[:, 1].cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        y_true = data.y.cpu().numpy()
        mask = data.test_mask.cpu().numpy()

    pr_auc = average_precision_score(y_true[mask], probs[mask])
    roc_auc = roc_auc_score(y_true[mask], probs[mask])
    f1 = f1_score(y_true[mask], preds[mask])
    print(f"[{name:10s}] Test PR-AUC: {pr_auc:.4f} | ROC-AUC: {roc_auc:.4f} | F1: {f1:.4f}")

train_and_eval("MLP", MLP(data.num_features, 32))
train_and_eval("GraphSAGE", GraphSAGE(data.num_features, 32))
