import numpy as np
import time

class PSO:
    def __init__(self, objective_func, bounds, constraints=None, n_particles=30, 
                 n_iterations=100, w=0.7, c1=1.5, c2=1.5):
        # Función objetivo a minimizar
        self.objective_func = objective_func
        # Límites [(min1, max1), (min2, max2), ...]
        self.bounds = np.array(bounds)
        # Función de restricciones
        self.constraints = constraints
        # Número de variables
        self.n_vars = len(bounds)
        # Parámetros del algoritmo
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w = w
        self.c1 = c1
        self.c2 = c2
        
        # Mejor solución global
        self.global_best_position = None
        self.global_best_fitness = float('inf')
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
    
    def _initialize_particles(self):
        # Inicializar posiciones aleatorias
        particles = np.random.uniform(
            low=self.bounds[:, 0],
            high=self.bounds[:, 1],
            size=(self.n_particles, self.n_vars)
        )
        
        # Inicializar velocidades
        velocities = np.random.uniform(
            low=-0.1 * (self.bounds[:, 1] - self.bounds[:, 0]),
            high=0.1 * (self.bounds[:, 1] - self.bounds[:, 0]),
            size=(self.n_particles, self.n_vars)
        )
        
        return particles, velocities
    
    def _apply_bounds(self, positions):
        # Asegurar que posiciones estén dentro de límites
        return np.clip(positions, self.bounds[:, 0], self.bounds[:, 1])
    
    def optimize(self, seed=None):
        # Algoritmo principal
        if seed is not None:
            np.random.seed(seed)
        
        start_time = time.time()
        
        # Inicializar
        particles, velocities = self._initialize_particles()
        personal_best_positions = particles.copy()
        personal_best_fitness = np.array([self._penalized_fitness(p) for p in particles])
        
        # Encontrar mejor global inicial
        best_idx = np.argmin(personal_best_fitness)
        self.global_best_position = personal_best_positions[best_idx].copy()
        self.global_best_fitness = personal_best_fitness[best_idx]
        
        # Iteraciones principales
        for iteration in range(self.n_iterations):
            for i in range(self.n_particles):
                # Coeficientes aleatorios
                r1 = np.random.random(self.n_vars)
                r2 = np.random.random(self.n_vars)
                
                # Actualizar velocidad
                cognitive = self.c1 * r1 * (personal_best_positions[i] - particles[i])
                social = self.c2 * r2 * (self.global_best_position - particles[i])
                velocities[i] = self.w * velocities[i] + cognitive + social
                
                # Limitar velocidad
                max_velocity = 0.2 * (self.bounds[:, 1] - self.bounds[:, 0])
                velocities[i] = np.clip(velocities[i], -max_velocity, max_velocity)
                
                # Actualizar posición
                particles[i] = particles[i] + velocities[i]
                particles[i] = self._apply_bounds(particles[i])
                
                # Evaluar fitness
                fitness = self._penalized_fitness(particles[i])
                
                # Actualizar mejor personal
                if fitness < personal_best_fitness[i]:
                    personal_best_fitness[i] = fitness
                    personal_best_positions[i] = particles[i].copy()
                    
                    # Actualizar mejor global
                    if fitness < self.global_best_fitness:
                        self.global_best_fitness = fitness
                        self.global_best_position = particles[i].copy()
            
            # Guardar historial
            self.convergence_history.append(self.global_best_fitness)
            
            if (iteration + 1) % 10 == 0:
                if self.global_best_fitness < 1e-6:
                    print(f"  Iteración {iteration + 1}/{self.n_iterations}: Fitness = {self.global_best_fitness:.2e}")
                else:
                    print(f"  Iteración {iteration + 1}/{self.n_iterations}: Fitness = {self.global_best_fitness:.6f}")
        
        execution_time = time.time() - start_time
        
        return {
            'best_solution': self.global_best_position,
            'best_fitness': self.global_best_fitness,
            'execution_time': execution_time,
            'convergence_history': self.convergence_history,
            'is_feasible': self._is_feasible(self.global_best_position)
        }
