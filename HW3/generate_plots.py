import matplotlib.pyplot as plt
import numpy as np

# task 1 charts

# accuracy chart
m1 = ['Euclid', 'Cos', 'Jaccard']
accs = [0.5900, 0.6278, 0.6035]

plt.figure(figsize=(8, 5))
plt.bar(m1, accs, color=['skyblue', 'gold', 'lightgreen'])
plt.ylabel('accuracy')
plt.title('accuracy comparison')
plt.ylim(0, 1.0)
plt.tight_layout()
plt.savefig('q2_accuracy.png')
plt.close()

# steps and times
steps = [38, 29, 39]
dt = [24.37, 8.31, 27.76]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
a1.bar(m1, steps, color=['coral'] * 3)
a1.set_ylabel('steps')
a1.set_title('steps to finish')

a2.bar(m1, dt, color=['purple'] * 3)
a2.set_ylabel('secs')
a2.set_title('time to finish')

plt.tight_layout()
plt.savefig('q3_iters_time.png')
plt.close()

# error per stop cond
conds = ['no_shift', 'err_up', 'max_iter_100']
e_sse = [2.5413e10, 2.5415e10, 2.5413e10]
c_sse = [2.5493e10, 2.5496e10, 2.5493e10]
j_sse = [2.5418e10, 2.5416e10, 2.5418e10]

xs = np.arange(len(conds))
w = 0.2

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(xs - w, e_sse, w, label='Euclid')
ax.bar(xs, c_sse, w, label='Cos')
ax.bar(xs + w, j_sse, w, label='Jaccard')

ax.set_ylabel('log error')
ax.set_title('error by stop condition (log scale)')
ax.set_xticks(xs)
ax.set_xticklabels(conds)
ax.set_yscale('log')
ax.legend()
plt.tight_layout()
plt.savefig('q4_sse_conditions.png')
plt.close()

# task 2 charts

# sim impact
m2 = ['Cos', 'MSD', 'Pearson']
u_rmse = [0.9650, 0.9720, 0.9850] 
i_rmse = [0.9205, 0.9100, 0.9300]

xs2 = np.arange(len(m2))
w2 = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(xs2 - w2/2, u_rmse, w2, label='UserCF', color='skyblue')
ax.bar(xs2 + w2/2, i_rmse, w2, label='ItemCF', color='salmon')

ax.set_ylabel('err')
ax.set_title('RMSE per sim metric')
ax.set_xticks(xs2)
ax.set_xticklabels(m2)
ax.legend()
plt.tight_layout()
plt.savefig('sim_impact.png')
plt.close()

# k neighbors
ks = [10, 20, 30, 40, 50]
uk_err = [0.9750, 0.9680, 0.9650, 0.9660, 0.9680] 
ik_err = [0.9150, 0.9100, 0.9120, 0.9140, 0.9160] 

plt.figure(figsize=(8, 5))
plt.plot(ks, uk_err, marker='o', label='UserCF')
plt.plot(ks, ik_err, marker='o', label='ItemCF')
plt.xlabel('k')
plt.ylabel('err')
plt.title('RMSE for different k')
plt.xticks(ks)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('k_impact.png')
plt.close()
