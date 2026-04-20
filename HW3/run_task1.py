import time
from task1 import MyKMeans, load_task1_data, check_acc

def start_task1():
    print("getting data...")
    X, y = load_task1_data('data.csv', 'label.csv')
    K = len(set(y))
    
    res = {}
    
    # run basic tests
    print("\n--- basic tests ---")
    metrics = ['euclidean', 'cosine', 'jaccard']
    for m in metrics:
        print(f"running {m}...")
        t0 = time.time()
        km = MyKMeans(k=K, max_steps=500, dist_type=m)
        km.fit(X, stop_cond="all")
        dt = time.time() - t0
        
        acc, _ = check_acc(km.preds, y, K)
        
        res[m] = {
            'err': km.error,
            'acc': acc,
            'steps': km.runs,
            'time': dt
        }
        print(f"[{m}] err: {km.error:.2f}, acc: {acc:.4f}, steps: {km.runs}, time: {dt:.2f}s")

    # test stop conditions
    print("\n--- stop conditions ---")
    
    q4_res = {m: {} for m in metrics}
    
    for m in metrics:
        print(f"\nchecking {m}:")
        
        # cond 1: no centroid shift
        km1 = MyKMeans(k=K, max_steps=1000, dist_type=m)
        km1.fit(X, stop_cond="centroid_no_change")
        q4_res[m]['centroid_no_change'] = km1.error
        print(f"[{m} - no center shift] err: {km1.error:.2f}, steps: {km1.runs}")
        
        # cond 2: error goes up
        km2 = MyKMeans(k=K, max_steps=1000, dist_type=m)
        km2.fit(X, stop_cond="sse_increase")
        q4_res[m]['sse_increase'] = km2.error
        print(f"[{m} - err goes up] err: {km2.error:.2f}, steps: {km2.runs}")
        
        # cond 3: hard step limit
        km3 = MyKMeans(k=K, max_steps=100, dist_type=m)
        km3.fit(X, stop_cond="max_iters") 
        q4_res[m]['max_iters_100'] = km3.error
        print(f"[{m} - max limits] err: {km3.error:.2f}, steps: {km3.runs}")

    return res, q4_res

if __name__ == '__main__':
    start_task1()
