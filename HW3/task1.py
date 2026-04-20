import numpy as np
import pandas as pd
from collections import Counter
import time

def euclid_dist(X, centers):
    # broadcast to get distance
    x_ext = X[:, np.newaxis, :]
    c_ext = centers[np.newaxis, :, :]
    return np.sqrt(np.sum((x_ext - c_ext) ** 2, axis=2))

def cos_dist(X, centers):
    # compute 1 - cos sim
    x_n = np.linalg.norm(X, axis=1, keepdims=True)
    c_n = np.linalg.norm(centers, axis=1, keepdims=True)
    
    # stop div by zero
    x_n[x_n == 0] = 1e-10
    c_n[c_n == 0] = 1e-10
    
    dots = np.dot(X, centers.T)
    sims = dots / (x_n @ c_n.T)
    
    # clip to prevent errors
    sims = np.clip(sims, -1.0, 1.0)
    
    return 1 - sims

def jaccard_dist(X, centers):
    # jaccard dist
    x_ext = X[:, np.newaxis, :]
    c_ext = centers[np.newaxis, :, :]
    
    mins = np.sum(np.minimum(x_ext, c_ext), axis=2)
    maxs = np.sum(np.maximum(x_ext, c_ext), axis=2)
    
    # no zero div
    maxs[maxs == 0] = 1e-10
    
    return 1 - (mins / maxs)


class MyKMeans:
    def __init__(self, k, max_steps=500, dist_type='euclidean'):
        self.k = k
        self.max_steps = max_steps
        self.dist_type = dist_type
        self.centers = None
        self.preds = None
        self.error = None
        self.runs = 0
        
        if dist_type == 'euclidean':
            self.get_d = euclid_dist
        elif dist_type == 'cosine':
            self.get_d = cos_dist
        elif dist_type == 'jaccard':
            self.get_d = jaccard_dist
        else:
            raise ValueError("bad metric")

    def fit(self, X, stop_cond="all"):
        # pick random start points
        np.random.seed(42)
        n = X.shape[0]
        r_idx = np.random.choice(n, self.k, replace=False)
        self.centers = X[r_idx].copy()
        
        last_e = float('inf')
        
        for step in range(self.max_steps):
            # assign points
            dists = self.get_d(X, self.centers)
            self.preds = np.argmin(dists, axis=1)
            
            # calc error
            curr_e = 0
            for i in range(self.k):
                pts = X[self.preds == i]
                if len(pts) > 0:
                    curr_e += np.sum((pts - self.centers[i]) ** 2)
            
            # see if we need to stop
            if stop_cond == "all" or stop_cond == "sse_increase":
                if curr_e > last_e:
                    self.error = curr_e
                    self.runs = step + 1
                    break

            # update centers
            new_c = np.zeros_like(self.centers)
            for i in range(self.k):
                pts = X[self.preds == i]
                if len(pts) > 0:
                    new_c[i] = np.mean(pts, axis=0)
                else:
                    new_c[i] = self.centers[i]
                    
            shift = np.sum((new_c - self.centers) ** 2)

            if stop_cond == "all" or stop_cond == "centroid_no_change":
                if shift == 0:
                    self.centers = new_c
                    self.error = curr_e
                    self.runs = step + 1
                    break

            if step == self.max_steps - 1:
                self.centers = new_c
                self.error = curr_e
                self.runs = step + 1
                break
                
            self.centers = new_c
            last_e = curr_e
            
def check_acc(preds, reals, k):
    # simple majority voting
    score = 0
    mapping = {}
    for i in range(k):
        inds = np.where(preds == i)[0]
        if len(inds) == 0:
            continue
            
        reals_in_c = reals[inds]
        
        max_l = Counter(reals_in_c).most_common(1)[0][0]
        mapping[i] = max_l
        
        score += np.sum(reals_in_c == max_l)
        
    return score / len(reals), mapping

def load_task1_data(data_path='data.csv', label_path='label.csv'):
    X = pd.read_csv(data_path, header=None).values
    y = pd.read_csv(label_path, header=None).values.flatten()
    return X, y
