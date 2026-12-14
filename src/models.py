from typing import List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CAT_COLS = ["store_code", "category_code", "product_code"]


def build_ridge_pipeline(feature_cols: List[str]) -> Pipeline:
    num_cols = [c for c in feature_cols if c not in CAT_COLS]
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )
    return Pipeline([("prep", pre), ("model", Ridge(alpha=10.0))])


def build_hgbr_model(feature_cols: List[str], random_state: int = 42) -> HistGradientBoostingRegressor:
    cat_mask = [c in CAT_COLS for c in feature_cols]
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=25,
        categorical_features=cat_mask,
        random_state=random_state,
    )


class DemandMLPNet(nn.Module):
    def __init__(self, n_num: int, n_stores: int, n_cats: int, n_prods: int):
        super().__init__()
        self.store_emb = nn.Embedding(n_stores, 4)
        self.cat_emb = nn.Embedding(n_cats, 4)
        self.prod_emb = nn.Embedding(n_prods, 6)
        in_dim = n_num + 4 + 4 + 6
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_num, x_store, x_cat, x_prod):
        e_s = self.store_emb(x_store)
        e_c = self.cat_emb(x_cat)
        e_p = self.prod_emb(x_prod)
        x = torch.cat([x_num, e_s, e_c, e_p], dim=1)
        return self.net(x).squeeze(1)


class PyTorchMLPRegressor:
    def __init__(
        self,
        feature_cols: List[str],
        n_stores: int,
        n_cats: int,
        n_prods: int,
        epochs: int = 12,
        batch_size: int = 1024,
        lr: float = 2e-3,
        seed: int = 42,
    ):
        self.feature_cols = feature_cols
        self.num_cols = [c for c in feature_cols if c not in CAT_COLS]
        self.n_stores = n_stores
        self.n_cats = n_cats
        self.n_prods = n_prods
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = None

    def fit(self, X_df, y):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        x_num = self.scaler.fit_transform(X_df[self.num_cols].values).astype(np.float32)
        x_s = X_df["store_code"].values.astype(np.int64)
        x_c = X_df["category_code"].values.astype(np.int64)
        x_p = X_df["product_code"].values.astype(np.int64)
        y_arr = np.asarray(y, dtype=np.float32)

        ds = TensorDataset(
            torch.from_numpy(x_num),
            torch.from_numpy(x_s),
            torch.from_numpy(x_c),
            torch.from_numpy(x_p),
            torch.from_numpy(y_arr),
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.model = DemandMLPNet(len(self.num_cols), self.n_stores, self.n_cats, self.n_prods)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.L1Loss()

        self.model.train()
        for _ in range(self.epochs):
            for b_num, b_s, b_c, b_p, b_y in loader:
                optimizer.zero_grad()
                pred = self.model(b_num, b_s, b_c, b_p)
                loss = criterion(pred, b_y)
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X_df) -> np.ndarray:
        self.model.eval()
        x_num = self.scaler.transform(X_df[self.num_cols].values).astype(np.float32)
        with torch.no_grad():
            pred = self.model(
                torch.from_numpy(x_num),
                torch.from_numpy(X_df["store_code"].values.astype(np.int64)),
                torch.from_numpy(X_df["category_code"].values.astype(np.int64)),
                torch.from_numpy(X_df["product_code"].values.astype(np.int64)),
            )
        return np.clip(pred.numpy(), 0.0, None)
