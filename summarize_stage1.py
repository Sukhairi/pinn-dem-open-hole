import glob
import json

def analyze_stage1():
    files = glob.glob("results/runs/s1_*.json")
    if not files:
        print("Belum ada file hasil Stage 1 di results/runs/")
        return

    results = []
    for f in files:
        with open(f, "r") as fp:
            results.append(json.load(fp))

    # Urutkan berdasarkan Error Sigma_yy terendah
    results.sort(key=lambda x: x.get("e_syy_fem", float("inf")))

    print("\n" + "=" * 70)
    print(f"{'Job ID':<15} {'Layers':<8} {'Neurons':<8} {'e_syy_fem':<12} {'SCF PINN':<10} {'Time (s)':<8}")
    print("=" * 70)

    for r in results:
        print(f"{r['job_id']:<15} {r['layers']:<8} {r['neurons']:<8} "
              f"{r['e_syy_fem']:<12.4e} {r['scf_pinn']:<10.4f} {r['wall_time']:<8.1f}")

    best = results[0]
    print("=" * 70)
    print(f"ARSIKTEKTUR TERBAIK : Layer = {best['layers']}, Neurons = {best['neurons']}")
    print(f"Error Sigma_yy      : {best['e_syy_fem']:.4e}")
    print(f"SCF Prediksi        : {best['scf_pinn']:.4f} (Target FEM ~ 3.2393)")
    print("=" * 70)
    print("\nPerintah untuk generate Stage 2 & 3:")
    print(f"python gen_jobs_2.py 2 {best['layers']} {best['neurons']}\n")

if __name__ == "__main__":
    analyze_stage1()