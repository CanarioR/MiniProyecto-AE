import numpy as np
import time

class LevyDE:
    def __init__(self, objective_func, bounds, constraints=None, pop_size=50, 
                 n_iterations=100, F=0.8, CR=0.9, beta=1.5):
        # Función objetivo a minimizar
        self.objective_func = objective_func
        # Límites
        self.bounds = np.array(bounds)
        # Función de restricciones
        self.constraints = constraints
        # Número de variables
        self.n_vars = len(bounds)
        # Parámetros del algoritmo
        self.pop_size = pop_size
        self.n_iterations = n_iterations
        self.F = F
        self.CR = CR
        self.beta = beta
        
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
        # Calcula fitness con penalización
        fitness = self.objective_func(solution)
        
        if self.constraints is not None:
            violations = self.constraints(solution)
            penalty = np.sum(np.maximum(0, violations) ** 2) * 1e6
            fitness += penalty
        
        return fitness
    
    def _levy_flight(self, size):
        # Genera pasos de vuelo de Lévy
        from math import gamma, sin, pi
        
        sigma_u = (
            gamma(1 + self.beta) * sin(pi * self.beta / 2) /
            (gamma((1 + self.beta) / 2) * self.beta * 2**((self.beta - 1) / 2))
        ) ** (1 / self.beta)
        
        u = np.random.normal(0, sigma_u, size)
        v = np.random.normal(0, 1, size)
        
        step = u / (np.abs(v) ** (1 / self.beta))
        return step
    
    def _initialize_population(self):
        # Inicializar población aleatoria
        population = np.random.uniform(
            low=self.bounds[:, 0],
            high=self.bounds[:, 1],
            size=(self.pop_size, self.n_vars)
        )
        return population
    
    def _apply_bounds(self, solutions):
        # Asegurar que soluciones estén dentro de límites
        return np.clip(solutions, self.bounds[:, 0], self.bounds[:, 1])
    
    def _mutate(self, population, idx, best_solution):
        # Mutación diferencial: DE/best/1
        candidates = [i for i in range(self.pop_size) if i != idx]
        a, b = np.random.choice(candidates, 2, replace=False)
        
        # Vector mutante
        mutant = best_solution + self.F * (population[a] - population[b])
        mutant = self._apply_bounds(mutant)
        
        return mutant
    
    def _crossover(self, target, mutant):
        # Cruce binomial
        trial = np.copy(target)
        j_rand = np.random.randint(self.n_vars)
        
        for j in range(self.n_vars):
            if np.random.random() < self.CR or j == j_rand:
                trial[j] = mutant[j]
        
        return trial
    
    def _levy_mutation(self, solution):
        # Mutación con vuelo de Lévy
        levy_step = self._levy_flight(self.n_vars)
        scale = 0.01 * (self.bounds[:, 1] - self.bounds[:, 0])
        mutated = solution + levy_step * scale
        mutated = self._apply_bounds(mutated)
        
        return mutated
    
    def optimize(self, seed=None):
        # Algoritmo principal
        if seed is not None:
            np.random.seed(seed)
        
        start_time = time.time()
        
        # Inicializar población
        population = self._initialize_population()
        fitness = np.array([self._penalized_fitness(ind) for ind in population])
        
        # Encontrar mejor inicial
        best_idx = np.argmin(fitness)
        self.best_solution = population[best_idx].copy()
        self.best_fitness = fitness[best_idx]
        
        # Evolución principal
        for iteration in range(self.n_iterations):
            for i in range(self.pop_size):
                # Mutación diferencial
                mutant = self._mutate(population, i, self.best_solution)
                
                # Cruce
                trial = self._crossover(population[i], mutant)
                
                # Aplicar vuelo de Lévy ocasionalmente
                if np.random.random() < 0.1:
                    trial = self._levy_mutation(trial)
                
                # Evaluación
                trial_fitness = self._penalized_fitness(trial)
                
                # Selección
                if trial_fitness < fitness[i]:
                    population[i] = trial
                    fitness[i] = trial_fitness
                    
                    # Actualizar mejor global
                    if trial_fitness < self.best_fitness:
                        self.best_fitness = trial_fitness
                        self.best_solution = trial.copy()
            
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
