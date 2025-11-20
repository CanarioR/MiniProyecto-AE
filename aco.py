import numpy as np
import time

class ACO:
    def __init__(self, objective_func, bounds, constraints=None, n_ants=30, 
                 n_iterations=100, alpha=1.0, beta=2.0, evaporation_rate=0.5, 
                 q=0.1, n_samples=25):
        # Función objetivo a minimizar
        self.objective_func = objective_func
        # Límites [(min1, max1), (min2, max2), ...]
        self.bounds = np.array(bounds)
        # Función de restricciones (retorna array de violaciones)
        self.constraints = constraints
        # Número de variables
        self.n_vars = len(bounds)
        # Parámetros del algoritmo
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.evaporation_rate = evaporation_rate
        self.q = q
        self.n_samples = n_samples
        
        # Matriz de feromonas (grilla discretizada)
        self.pheromones = np.ones(tuple([n_samples] * self.n_vars))
        
        # Mejor solución
        self.best_solution = None
        self.best_fitness = float('inf')
        self.convergence_history = []
        
    def _is_feasible(self, solution):
        # Verifica si la solución cumple las restricciones
        if self.constraints is None:
            return True
        violations = self.constraints(solution)
        return np.all(violations <= 0)
    
    def _penalized_fitness(self, solution):
        # Calcula fitness con penalización por violación de restricciones
        fitness = self.objective_func(solution)
        
        if self.constraints is not None:
            violations = self.constraints(solution)
            # Penalización cuadrática por violaciones
            penalty = np.sum(np.maximum(0, violations) ** 2) * 1e6
            fitness += penalty
        
        return fitness
    
    def _continuous_to_discrete(self, value, dim):
        # Convierte valor continuo a índice discreto
        min_val, max_val = self.bounds[dim]
        normalized = (value - min_val) / (max_val - min_val)
        index = int(normalized * (self.n_samples - 1))
        return np.clip(index, 0, self.n_samples - 1)
    
    def _discrete_to_continuous(self, index, dim):
        # Convierte índice discreto a valor continuo
        min_val, max_val = self.bounds[dim]
        normalized = index / (self.n_samples - 1)
        return min_val + normalized * (max_val - min_val)
    
    def _construct_solution(self):
        # Construye una solución usando feromonas
        solution = np.zeros(self.n_vars)
        
        for dim in range(self.n_vars):
            # Obtener perfil de feromonas para esta dimensión
            other_dims = [i for i in range(self.n_vars) if i != dim]
            pheromone_slice = np.mean(self.pheromones, axis=tuple(other_dims))
            
            # Heurística simple (uniforme)
            heuristic = np.ones(self.n_samples)
            
            # Calcular probabilidades
            numerator = (pheromone_slice ** self.alpha) * (heuristic ** self.beta)
            denominator = np.sum(numerator)
            
            if denominator > 0:
                probabilities = numerator / denominator
            else:
                probabilities = np.ones(self.n_samples) / self.n_samples
            
            # Seleccionar índice
            selected_index = np.random.choice(self.n_samples, p=probabilities)
            solution[dim] = self._discrete_to_continuous(selected_index, dim)
        
        return solution
    
    def _update_pheromones(self, all_solutions, all_fitness):
        # Evaporación
        self.pheromones *= (1 - self.evaporation_rate)
        
        # Deposición
        for solution, fitness in zip(all_solutions, all_fitness):
            if fitness == float('inf') or fitness > 1e10:
                continue
            
            # Convertir solución a índices
            indices = tuple([self._continuous_to_discrete(solution[i], i) 
                           for i in range(self.n_vars)])
            
            # Depósito inversamente proporcional al fitness
            deposit = self.q / (1 + fitness)
            self.pheromones[indices] += deposit
    
    def optimize(self, seed=None):
        # Algoritmo principal
        if seed is not None:
            np.random.seed(seed)
        
        start_time = time.time()
        
        for iteration in range(self.n_iterations):
            all_solutions = []
            all_fitness = []
            
            # Construir soluciones
            for _ in range(self.n_ants):
                solution = self._construct_solution()
                fitness = self._penalized_fitness(solution)
                
                all_solutions.append(solution)
                all_fitness.append(fitness)
                
                # Actualizar mejor solución
                if fitness < self.best_fitness:
                    self.best_fitness = fitness
                    self.best_solution = solution.copy()
            
            # Actualizar feromonas
            self._update_pheromones(all_solutions, all_fitness)
            
            # Guardar historial
            self.convergence_history.append(self.best_fitness)
            
            if (iteration + 1) % 10 == 0:
                if self.best_fitness < 1e-6:
                    print(f"  Iteración {iteration + 1}/{self.n_iterations}: Fitness = {self.best_fitness:.2e}")
                else:
                    print(f"  Iteración {iteration + 1}/{self.n_iterations}: Fitness = {self.best_fitness:.6f}")
        
        execution_time = time.time() - start_time
        
        return {
            'best_solution': self.best_solution,
            'best_fitness': self.best_fitness,
            'execution_time': execution_time,
            'convergence_history': self.convergence_history,
            'is_feasible': self._is_feasible(self.best_solution)
        }
