import numpy as np
import matplotlib.pyplot as plt
from aco import ACO
from pso import PSO
from levy_de import LevyDE

# Definir función objetivo del Problema 2
def pressure_vessel_objective(x):
    x1, x2, x3, x4 = x
    # Costo total de manufactura
    cost = (0.6224 * x1 * x3 * x4 + 
            1.7781 * x2 * x3**2 + 
            3.1661 * x1**2 * x4 + 
            19.84 * x1**2 * x3)
    return cost

# Restricciones del problema
def pressure_vessel_constraints(x):
    x1, x2, x3, x4 = x
    
    g1 = -x1 + 0.0193 * x3
    g2 = -x2 + 0.00954 * x3
    g3 = -np.pi * x3**2 * x4 - (4/3) * np.pi * x3**3 + 1296000
    g4 = x4 - 240
    
    return np.array([g1, g2, g3, g4])

# Límites del problema
bounds = [(0, 100), (0, 100), (10, 200), (10, 200)]

def plot_convergence(results, filename='problema2_convergencia.png'):
    plt.figure(figsize=(12, 7))
    
    colors = {'ACO': 'blue', 'PSO': 'green', 'Levy+DE': 'red'}
    
    for algo_name, result in results.items():
        plt.plot(result['convergence_history'], 
                label=algo_name, 
                color=colors[algo_name],
                linewidth=2)
    
    plt.xlabel('Iteración', fontsize=14)
    plt.ylabel('Mejor Fitness (Costo)', fontsize=14)
    plt.title('Problema 2: Recipiente de Presión - Convergencia', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Gráfica guardada: {filename}")

def check_constraints(x):
    # Verifica si todas las restricciones se cumplen
    violations = pressure_vessel_constraints(x)
    constraint_names = ['g1', 'g2', 'g3', 'g4']
    
    print("  Verificación de restricciones:")
    all_satisfied = True
    for i, (name, violation) in enumerate(zip(constraint_names, violations)):
        status = "✓ OK" if violation <= 0 else "✗ VIOLADA"
        if violation > 0:
            all_satisfied = False
        print(f"    {name}(x) = {violation:12.6f} <= 0  {status}")
    
    return all_satisfied

def run_single_experiment(algo_class, algo_name, seed):
    print(f"\n  Ejecutando {algo_name} (semilla {seed})...")
    
    if algo_name == 'ACO':
        optimizer = algo_class(
            objective_func=pressure_vessel_objective,
            bounds=bounds,
            constraints=pressure_vessel_constraints,
            n_ants=20,
            n_iterations=50,
            alpha=1.0,
            beta=2.0,
            evaporation_rate=0.5
        )
    elif algo_name == 'PSO':
        optimizer = algo_class(
            objective_func=pressure_vessel_objective,
            bounds=bounds,
            constraints=pressure_vessel_constraints,
            n_particles=20,
            n_iterations=50,
            w=0.7,
            c1=1.5,
            c2=1.5
        )
    else:  # Levy+DE
        optimizer = algo_class(
            objective_func=pressure_vessel_objective,
            bounds=bounds,
            constraints=pressure_vessel_constraints,
            pop_size=30,
            n_iterations=50,
            F=0.8,
            CR=0.9,
            beta=1.5
        )
    
    result = optimizer.optimize(seed=seed)
    return result

def main():
    print("="*100)
    print("PROBLEMA 2: DISEÑO Y OPTIMIZACIÓN DE RECIPIENTE DE PRESIÓN")
    print("="*100)
    print("\nObjetivo: min f(x) = 0.6224x₁x₃x₄ + 1.7781x₂x₃² + 3.1661x₁²x₄ + 19.84x₁²x₃")
    print("\nRestricciones:")
    print("  g₁(x) = -x₁ + 0.0193x₃ ≤ 0")
    print("  g₂(x) = -x₂ + 0.00954x₃ ≤ 0")
    print("  g₃(x) = -πx₃²x₄ - (4/3)πx₃³ + 1296000 ≤ 0")
    print("  g₄(x) = x₄ - 240 ≤ 0")
    print("\nLímites: 0 ≤ x₁,x₂ ≤ 100, 10 ≤ x₃,x₄ ≤ 200")
    print("\nAlgoritmos: ACO, PSO, Levy+DE")
    print("Semillas: 1, 2, 3, 4, 5")
    
    algorithms = [
        (ACO, 'ACO'),
        (PSO, 'PSO'),
        (LevyDE, 'Levy+DE')
    ]
    
    seeds = [1, 2, 3, 4, 5]
    
    # Almacenar todos los resultados
    all_results = {}
    
    for algo_class, algo_name in algorithms:
        print(f"\n{'='*100}")
        print(f"EJECUTANDO {algo_name}")
        print(f"{'='*100}")
        
        results_list = []
        
        for seed in seeds:
            result = run_single_experiment(algo_class, algo_name, seed)
            results_list.append(result)
        
        all_results[algo_name] = results_list
    
    # Calcular estadísticas
    print("\n" + "="*100)
    print("RESULTADOS FINALES")
    print("="*100)
    print(f"\n{'Algoritmo':<15} {'Mejor Costo':<15} {'Promedio':<15} {'Desv. Std':<15} {'Tiempo Prom (s)':<18}")
    print("-"*100)
    
    best_solutions = {}
    
    for algo_name, results_list in all_results.items():
        # Filtrar solo soluciones factibles
        feasible_results = [r for r in results_list if r['is_feasible']]
        
        if len(feasible_results) > 0:
            fitness_values = [r['best_fitness'] for r in feasible_results]
            time_values = [r['execution_time'] for r in results_list]
            
            best_fitness = np.min(fitness_values)
            mean_fitness = np.mean(fitness_values)
            std_fitness = np.std(fitness_values)
            mean_time = np.mean(time_values)
            
            # Guardar mejor solución
            best_idx = np.argmin(fitness_values)
            best_solutions[algo_name] = feasible_results[best_idx]
        else:
            # Si no hay soluciones factibles, tomar la mejor aunque viole restricciones
            fitness_values = [r['best_fitness'] for r in results_list]
            time_values = [r['execution_time'] for r in results_list]
            
            best_fitness = np.min(fitness_values)
            mean_fitness = np.mean(fitness_values)
            std_fitness = np.std(fitness_values)
            mean_time = np.mean(time_values)
            
            best_idx = np.argmin(fitness_values)
            best_solutions[algo_name] = results_list[best_idx]
        
        print(f"{algo_name:<15} {best_fitness:<15.2f} {mean_fitness:<15.2f} {std_fitness:<15.2f} {mean_time:<18.4f}")
    
    # Mostrar mejores soluciones
    print("\n" + "="*100)
    print("MEJORES SOLUCIONES ENCONTRADAS")
    print("="*100)
    
    for algo_name, result in best_solutions.items():
        x = result['best_solution']
        fitness = result['best_fitness']
        is_feasible = result['is_feasible']
        
        print(f"\n{algo_name}:")
        print(f"  Costo total: ${fitness:.2f}")
        print(f"  Factible: {'SÍ' if is_feasible else 'NO'}")
        print(f"  Variables:")
        print(f"    x₁ (Th - Espesor recipiente): {x[0]:.4f}")
        print(f"    x₂ (Ts - Espesor cabeza):     {x[1]:.4f}")
        print(f"    x₃ (R - Radio):               {x[2]:.4f}")
        print(f"    x₄ (L - Longitud):            {x[3]:.4f}")
        
        check_constraints(x)
    
    # Generar gráfica de convergencia con un experimento
    print("\n" + "="*100)
    print("GENERANDO GRÁFICA DE CONVERGENCIA")
    print("="*100)
    
    convergence_results = {}
    for algo_class, algo_name in algorithms:
        print(f"\nEjecutando {algo_name} para gráfica...")
        result = run_single_experiment(algo_class, algo_name, seed=1)
        convergence_results[algo_name] = result
    
    plot_convergence(convergence_results)
    
    print("\n" + "="*100)
    print("EXPERIMENTO COMPLETADO")
    print("="*100)

if __name__ == "__main__":
    main()
