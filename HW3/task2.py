import pandas as pd
import numpy as np
import math
import time

class MyRecSys:
    def __init__(self, dpath="data_task_2/ratings_small.csv"):
        print("reading data...")
        self.data = pd.read_csv(dpath)
        
        # get unique ids
        self.u_ids = self.data['userId'].unique()
        self.i_ids = self.data['movieId'].unique()
        
        self.u_map = {u: i for i, u in enumerate(self.u_ids)}
        self.i_map = {i: idx for idx, i in enumerate(self.i_ids)}
        
        self.num_u = len(self.u_ids)
        self.num_i = len(self.i_ids)
        
        self.data['u'] = self.data['userId'].map(self.u_map)
        self.data['i'] = self.data['movieId'].map(self.i_map)
        
        # 5 chunks
        np.random.seed(42)
        shuf = np.random.permutation(len(self.data))
        self.chunks = np.array_split(shuf, 5)

    def score(self, m_type='PMF', sim='cosine', k=40, is_user=True):
        errs = []
        abss = []
        
        for c in range(5):
            t_inds = self.chunks[c]
            tr_inds = np.concatenate([self.chunks[x] for x in range(5) if x != c])
            
            tr_data = self.data.iloc[tr_inds]
            t_data = self.data.iloc[t_inds]
            
            if m_type == 'PMF':
                e, a = self.run_pmf(tr_data, t_data)
            elif m_type == 'KNN':
                e, a = self.run_knn(tr_data, t_data, sim, k, is_user)
            
            errs.append(e)
            abss.append(a)
            
        return np.mean(errs), np.mean(abss)
        
    def run_pmf(self, tr, te, f=20, lr=0.005, l2=0.02, iters=20):
        # start random
        P = np.random.normal(0, 0.1, (self.num_u, f))
        Q = np.random.normal(0, 0.1, (self.num_i, f))
        
        tr_vals = tr[['u', 'i', 'rating']].values
        
        for _ in range(iters):
            for u, i, r in tr_vals:
                u, i = int(u), int(i)
                dif = r - np.dot(P[u], Q[i])
                
                p_n = P[u] + lr * (dif * Q[i] - l2 * P[u])
                q_n = Q[i] + lr * (dif * P[u] - l2 * Q[i])
                
                P[u] = p_n
                Q[i] = q_n

        te_vals = te[['u', 'i', 'rating']].values
        p_res = np.sum(P[te_vals[:, 0].astype(int)] * Q[te_vals[:, 1].astype(int)], axis=1)
        p_res = np.clip(p_res, 0.5, 5.0)
        
        e = np.sqrt(np.mean((p_res - te_vals[:, 2])**2))
        a = np.mean(np.abs(p_res - te_vals[:, 2]))
        return e, a
        
    def run_knn(self, tr, te, s_metric, k, is_u):
        # fill matrix
        mat = np.full((self.num_u, self.num_i), np.nan)
        tr_vals = tr[['u', 'i', 'rating']].values
        for u, i, r in tr_vals:
            mat[int(u), int(i)] = r
            
        te_vals = te[['u', 'i', 'rating']].values
        
        if is_u:
            return self.get_preds(mat, te_vals, k, s_metric, True)
        else:
            return self.get_preds(mat.T, te_vals[:, [1, 0, 2]], k, s_metric, False)

    def calc_s(self, mat, m):
        n = mat.shape[0]
        s = np.zeros((n, n))
        
        avgs = np.nanmean(mat, axis=1, keepdims=True)
        mat_c = mat - avgs
        
        if m == 'cosine':
            m0 = np.nan_to_num(mat)
            ns = np.linalg.norm(m0, axis=1)
            ns[ns == 0] = 1e-10
            s = np.dot(m0, m0.T) / np.outer(ns, ns)
        elif m == 'pearson':
            m0 = np.nan_to_num(mat_c)
            ns = np.linalg.norm(m0, axis=1)
            ns[ns == 0] = 1e-10
            s = np.dot(m0, m0.T) / np.outer(ns, ns)
        elif m == 'msd':
            m0 = np.nan_to_num(mat)
            mask = ~np.isnan(mat)
            
            m2 = np.square(m0)
            
            t1 = np.dot(m2, mask.T)
            t2 = np.dot(mask, m2.T)
            t3 = -2 * np.dot(m0, m0.T)
            
            co = np.dot(mask, mask.T)
            
            dist = (t1 + t2 + t3) / np.clip(co, 1, np.inf)
            dist = np.clip(dist, 0, np.inf)
            
            s = 1 / (dist + 1)
            s[co == 0] = 0
            np.fill_diagonal(s, 1)
        return s

    def get_preds(self, mat, te, k, sm, is_u):
        s = self.calc_s(mat, sm)
        np.fill_diagonal(s, 0)
        
        ps = []
        rs = []
        avgs = np.nanmean(mat, axis=1)
        
        for u, i, r in te:
            u, i = int(u), int(i)
            # find people who watched
            mask = ~np.isnan(mat[:, i])
            s_u = s[u, mask]
            
            if len(s_u) == 0:
                ps.append(avgs[u] if not np.isnan(avgs[u]) else 3.0)
                rs.append(r)
                continue
                
            # top
            tops = np.argsort(s_u)[-k:]
            top_s = s_u[tops]
            
            # vals
            usrs = np.where(mask)[0][tops]
            top_r = mat[usrs, i]
            
            if np.sum(np.abs(top_s)) > 0:
                p = np.sum(top_s * top_r) / np.sum(np.abs(top_s))
            else:
                p = avgs[u] if not np.isnan(avgs[u]) else 3.0
                
            ps.append(np.clip(p, 0.5, 5.0))
            rs.append(r)
            
        ps = np.array(ps)
        rs = np.array(rs)
        
        e = np.sqrt(np.mean((ps - rs)**2))
        a = np.mean(np.abs(ps - rs))
        return e, a

def do_task2():
    sys = MyRecSys()
    
    print("\n--- starting models ---")
    pmf_e, pmf_a = sys.score(m_type='PMF')
    print(f"PMF        - err: {pmf_e:.4f}, abs: {pmf_a:.4f}")
    
    u_e, u_a = sys.score(m_type='KNN', sim='cosine', k=40, is_user=True)
    print(f"User-CF    - err: {u_e:.4f}, abs: {u_a:.4f}")
    
    i_e, i_a = sys.score(m_type='KNN', sim='cosine', k=40, is_user=False)
    print(f"Item-CF    - err: {i_e:.4f}, abs: {i_a:.4f}")
    
    print("\n--- testing sim ---")
    sims = ['cosine', 'msd', 'pearson']
    for s in sims:
        ue, _ = sys.score(m_type='KNN', sim=s, k=40, is_user=True)
        ie, _ = sys.score(m_type='KNN', sim=s, k=40, is_user=False)
        print(f"User-CF [{s}] - err: {ue:.4f}")
        print(f"Item-CF [{s}] - err: {ie:.4f}")
        
    print("\n--- testing k ---")
    ks = [10, 20, 30, 40, 50]
    for k in ks:
        ue, _ = sys.score(m_type='KNN', sim='cosine', k=k, is_user=True)
        ie, _ = sys.score(m_type='KNN', sim='cosine', k=k, is_user=False)
        print(f"User-CF [K={k}] - err: {ue:.4f}")
        print(f"Item-CF [K={k}] - err: {ie:.4f}")

if __name__ == '__main__':
    do_task2()
