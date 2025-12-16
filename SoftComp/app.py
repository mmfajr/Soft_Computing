from flask import Flask, render_template, request, jsonify
import random, io
import numpy as np
import pandas as pd
import json

app = Flask(__name__)

# --- ROUTES ---

@app.route('/')
def tugas_1():
    return render_template('tugas1.html', title='Tugas 1 : Pengenalan Soft Computing')

@app.route('/tugas2', methods=['GET', 'POST'])
def tugas_2():
    result = None
    if request.method == "POST":
        try:
            durasi = float(request.form["durasi"])
            stres = float(request.form["stres"])
            result = fuzzy_sugeno(durasi, stres)
        except ValueError:
            pass
    return render_template("tugas2.html", result=result, title="Tugas 2 : Fuzzy Sugeno")

@app.route('/tugas3', methods=['GET', 'POST'])
def tugas3():
    result = None
    if request.method == 'POST':
        pop_size = int(request.form['pop_size'])
        generations = int(request.form['generations'])
        crossover_rate = float(request.form['crossover_rate'])
        mutation_rate = float(request.form['mutation_rate'])
        
        # Jalankan GA Knapsack
        history, best_val, output_text = run_ga_knapsack(pop_size, generations, crossover_rate, mutation_rate)
        
        interpretasi = "Solusi optimal." if best_val >= 15 else "Solusi cukup baik."
        
        result = {
            'output': output_text, 
            'interpretasi': interpretasi,
            'history': json.dumps(history), # Data untuk grafik
            'best_value': best_val
        }
    return render_template('tugas3.html', title="Tugas 3 : GA Knapsack", result=result)

@app.route('/tugas4', methods=['GET', 'POST'])
def tugas4():
    result = None
    if request.method == 'POST':
        pop_size = int(request.form['pop_size'])
        generations = int(request.form['generations'])
        tournament_k = int(request.form['tournament_k'])
        crossover_rate = float(request.form['crossover_rate'])
        mutation_rate = float(request.form['mutation_rate'])
        elite_size = int(request.form['elite_size'])
        
        # Jalankan GA TSP
        output_text, best_dist, history = run_tsp_ga(pop_size, generations, tournament_k, crossover_rate, mutation_rate, elite_size)

        if best_dist == -1:
             interpretasi = "Error membaca file."
        elif best_dist < 2000:
            interpretasi = "Rute sangat optimal."
        else:
            interpretasi = "Rute ditemukan."

        result = {
            'output': output_text, 
            'interpretasi': interpretasi,
            'history': json.dumps(history), # Data untuk animasi canvas
            'best_dist': best_dist
        }

    return render_template('tugas4.html', title="Tugas 4 : GA TSP", result=result)

# === LOGIKA FUZZY SUGENO (TUGAS 2) ===
def fuzzy_sugeno(durasi, stres):
    # Fuzzifikasi
    μ_pendek = max(0, min(1, (5 - durasi) / 2)) if durasi <= 5 else 0
    μ_cukup = max(0, min((durasi - 4) / 2, (8 - durasi) / 2))
    μ_panjang = max(0, min(1, (durasi - 6) / 2)) if durasi >= 6 else 0

    μ_rendah = max(0, min(1, (5 - stres) / 3)) if stres <= 5 else 0
    μ_sedang = max(0, min((stres - 3) / 2, (7 - stres) / 2))
    μ_tinggi = max(0, min(1, (stres - 5) / 3)) if stres >= 5 else 0

    # Rules & Inferensi
    rules = [
        (μ_pendek, μ_tinggi, 20), (μ_pendek, μ_sedang, 40), (μ_pendek, μ_rendah, 50),
        (μ_cukup, μ_tinggi, 50), (μ_cukup, μ_sedang, 70), (μ_cukup, μ_rendah, 85),
        (μ_panjang, μ_tinggi, 60), (μ_panjang, μ_sedang, 80), (μ_panjang, μ_rendah, 100)
    ]

    total_wz, total_w = 0, 0
    for μ_dur, μ_stres, z in rules:
        w = min(μ_dur, μ_stres)
        total_wz += w * z
        total_w += w

    z_final = total_wz / total_w if total_w != 0 else 0

    if z_final < 50: kategori, emoji = "Buruk", "😴"
    elif 50 <= z_final < 75: kategori, emoji = "Sedang", "😐"
    else: kategori, emoji = "Baik", "🌙"

    return {
        "durasi": durasi, "stres": stres,
        "μ_pendek": round(μ_pendek, 2), "μ_cukup": round(μ_cukup, 2), "μ_panjang": round(μ_panjang, 2),
        "μ_rendah": round(μ_rendah, 2), "μ_sedang": round(μ_sedang, 2), "μ_tinggi": round(μ_tinggi, 2),
        "z_final": round(z_final, 2), "kategori": kategori, "emoji": emoji,
        "penjelasan": f"Skor {z_final:.2f} masuk kategori {kategori}."
    }

# === LOGIKA GA KNAPSACK (TUGAS 3) ===
def run_ga_knapsack(pop_size, generations, crossover_rate, mutation_rate):
    items = {'A': {'w': 12, 'v': 4}, 'B': {'w': 1, 'v': 2}, 'C': {'w': 2, 'v': 2}, 'D': {'w': 1, 'v': 1}}
    capacity = 15
    item_list = list(items.keys())
    
    def decode(chrom):
        w, v, chosen = 0, 0, []
        for i, gene in enumerate(chrom):
            if gene == 1:
                key = item_list[i]
                w += items[key]['w']
                v += items[key]['v']
                chosen.append(key)
        return chosen, w, v

    def fitness(chrom):
        _, w, v = decode(chrom)
        return v if w <= capacity else 0

    # Init Pop
    pop = [[random.randint(0, 1) for _ in range(4)] for _ in range(pop_size)]
    history = [] # Simpan fitness terbaik per generasi
    output_buffer = io.StringIO()

    for gen in range(generations):
        fits = [fitness(ch) for ch in pop]
        best_idx = fits.index(max(fits))
        history.append(max(fits))
        
        # Log text
        print(f"Gen {gen+1}: Best Fit {max(fits)} | Chrom {pop[best_idx]}", file=output_buffer)

        # Selection & Evolution (Simplified)
        new_pop = [pop[best_idx]] # Elitism
        while len(new_pop) < pop_size:
            p1, p2 = random.choices(pop, weights=fits, k=2) if sum(fits) > 0 else random.choices(pop, k=2)
            # Crossover
            if random.random() < crossover_rate:
                pt = random.randint(1, 3)
                c1 = p1[:pt] + p2[pt:]
                c2 = p2[:pt] + p1[pt:]
            else:
                c1, c2 = p1[:], p2[:]
            # Mutation
            c1 = [1-g if random.random() < mutation_rate else g for g in c1]
            c2 = [1-g if random.random() < mutation_rate else g for g in c2]
            new_pop.extend([c1, c2])
        pop = new_pop[:pop_size]

    final_fits = [fitness(ch) for ch in pop]
    best_chrom = pop[final_fits.index(max(final_fits))]
    sel, w, v = decode(best_chrom)
    
    return history, v, output_buffer.getvalue()

# === LOGIKA GA TSP (TUGAS 4) ===
def run_tsp_ga(pop_size, generations, tournament_k, pc, pm, elite_size):
    output = io.StringIO()
    history = [] # Simpan rute terbaik per generasi untuk animasi

    # Mock Data jika file tidak ada (Agar aplikasi tidak crash saat demo)
    try:
        path = '3.b. TSP - AG (2).xlsx'
        df = pd.read_excel(path, index_col=0)
        dist_matrix = df.values.astype(float)
        cities = list(df.index)
    except:
        print("File Excel tidak ditemukan, menggunakan Dummy Data.", file=output)
        cities = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
        n = len(cities)
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j: dist_matrix[i][j] = random.randint(10, 100)

    def route_dist(route):
        return sum(dist_matrix[route[i], route[(i+1)%len(route)]] for i in range(len(route)))

    pop = [random.sample(range(len(cities)), len(cities)) for _ in range(pop_size)]
    
    for gen in range(generations):
        pop.sort(key=lambda x: route_dist(x))
        best_route = pop[0]
        best_d = route_dist(best_route)
        
        # Simpan snapshot untuk animasi (Simpan nama kota agar frontend mudah render)
        if gen % 10 == 0 or gen == generations-1:
            history.append({
                'gen': gen,
                'distance': round(best_d, 2),
                'route': [cities[i] for i in best_route]
            })
            print(f"Gen {gen}: Jarak {best_d}", file=output)

        # Evolution logic (Simplified for brevity)
        new_pop = pop[:elite_size]
        while len(new_pop) < pop_size:
            # Tournament
            p1 = min(random.sample(pop, tournament_k), key=lambda x: route_dist(x))
            p2 = min(random.sample(pop, tournament_k), key=lambda x: route_dist(x))
            
            # Ordered Crossover
            if random.random() < pc:
                a, b = sorted(random.sample(range(len(p1)), 2))
                child = [-1]*len(p1)
                child[a:b+1] = p1[a:b+1]
                p2_idx = 0
                for i in range(len(child)):
                    if child[i] == -1:
                        while p2[p2_idx] in child: p2_idx+=1
                        child[i] = p2[p2_idx]
            else:
                child = p1[:]
            
            # Swap Mutation
            if random.random() < pm:
                a, b = random.sample(range(len(child)), 2)
                child[a], child[b] = child[b], child[a]
            
            new_pop.append(child)
        pop = new_pop

    best_overall = pop[0]
    best_val = route_dist(best_overall)
    
    return output.getvalue(), best_val, history

if __name__ == '__main__':
    app.run(debug=True)