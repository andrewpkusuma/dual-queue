import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
from collections import deque
import itertools

@dataclass
class WorkerState:
    """State information for a single worker"""
    id: int
    q: float  # Physical queue length (number of tasks)
    q_bar: float  # Virtual queue length (cumulative cost)
    sigma: float  # Motivation/efficiency
    r: float  # Reliability/reputation [0, 1]
    phi: float  # Cost weight parameter
    skillset: np.ndarray  # Worker's skillset vector
    
@dataclass
class Task:
    """Task information"""
    id: int
    arrival_time: int
    requirements: np.ndarray  # Task requirement vector
    ttl: int  # Time To Live (in time slots)
    features: Optional[np.ndarray] = None  # Optional additional features
    
@dataclass
class Assignment:
    """Assignment decision"""
    task_id: int
    worker_id: int
    cost: float
    effective_cost: float
    task_suitability: float
    task_requirements: np.ndarray
    ttl: int
    arrival_time: int

@dataclass
class TaskInQueue:
    """Task currently in worker's queue"""
    task_id: int
    cost: float
    task_suitability: float
    requirements: np.ndarray
    arrival_time: int
    expiry_time: int # Absolute time slot when task expires

class OnlineLyapunovAssignment:
    """
    Online Lyapunov Optimization Algorithm for Task Assignment with Skill Matching
    
    Minimizes: (1/T) Σ_t Σ_i Σ_w x_{w,i}(t) · [σ_w(t)r_w(t) - q_w(t) - ρ_{w,i}(t)(φ_w + q̄_w(t))]
    
    Features:
    - Skill-based task matching using cosine similarity and projection
    - Dynamic reliability updates based on task completion
    - Heterogeneous task-worker costs based on skill fit
    - Queue stability via Lyapunov drift
    """
    
    def __init__(self, num_workers: int, skill_dim: int, 
                 phi: np.ndarray = None, alpha: float = 0.5):
        """
        Initialize the assignment system
        
        Args:
            num_workers: Number of workers (N)
            skill_dim: Dimension of skill/requirement vectors
            phi: Cost weight parameters for each worker [N]. If None, defaults to 1.0
            alpha: Weight for combining cosine similarity and projection (0 to 1)
        """
        self.num_workers = num_workers
        self.skill_dim = skill_dim
        self.alpha = alpha
        
        # Initialize queues
        self.q = np.zeros(num_workers)  # Physical queues
        self.q_bar = np.zeros(num_workers)  # Virtual queues
        
        # Cost weight parameters
        self.phi = phi if phi is not None else np.ones(num_workers)
        
        # Track tasks in each worker's queue (for completion tracking)
        self.worker_queues: List[deque] = [deque() for _ in range(num_workers)]
        
        # Global Queue for unassigned tasks (Admission Control)
        self.global_queue: deque = deque()
        
        # Reliability tracking
        self.reliability_history = {w: [] for w in range(num_workers)}
        self.completion_attempts = {w: 0 for w in range(num_workers)}
        self.successful_completions = {w: 0 for w in range(num_workers)}
        
        # Statistics tracking
        self.stats = {
            'time_slots': [],
            'q_history': [],
            'q_bar_history': [],
            'objective_values': [],
            'assignments': [],
            'avg_queue_length': [],
            'avg_cost_queue': [],
            'reliability_history': {w: [] for w in range(num_workers)},
            'avg_task_suitability': [], # Tracks ASSIGNMENT quality (intent)
            'global_expiry_counts': [],   # Tasks expired while Unassigned (Global Queue)
            'worker_failure_counts': [],  # Tasks expired after Assignment (Worker Queue)
            'cumulative_global_expired': 0,
            'cumulative_worker_failed': 0,
            'cumulative_expired': 0,
            'expiry_rate': [],       # Expired / (Completed + Expired)
            'last_completions': [],   # Track completions for rate calculation
            'avg_completion_quality': [], # Tracks COMPLETED quality (result)
            'avg_completion_time': [],
            'assignment_wait_times': [], # Time waited in global queue before assignment
            'expiry_wait_times': [],     # Time waited in global queue before expiry
        }
        
        self.current_time = 0

    def compute_cost_matrix(self, tasks: List[Task], 
                           worker_states: List[WorkerState],
                           lambda_mismatch: float = 5.0,
                           lambda_waste: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute cost matrix using Asymmetric Difference Metric.
        Hierarchy: Exact Match > Super Worker > Mismatch
        """
        K = len(tasks)
        N = len(worker_states)
        
        if K == 0 or N == 0:
            return np.zeros((K, N)), np.zeros((K, N))

        # 1. Stack and Broadcast for Pairwise Comparison
        # Task shape: (K, 1, D)
        task_reqs = np.stack([t.requirements for t in tasks])[:, np.newaxis, :]
        
        # Worker shape: (1, N, D)
        worker_skills = np.stack([w.skillset for w in worker_states])[np.newaxis, :, :]
        
        # 2. Compute Difference Vector (Worker - Task)
        # Shape: (K, N, D)
        diff = worker_skills - task_reqs
        
        # 3. Split into Deficit (Missing) and Excess (Extra)
        # Deficit: Where Worker < Task (Mismatch) -> Magnitude of "Missing"
        deficit = np.maximum(0, -diff)
        
        # Excess: Where Worker > Task (Super Worker) -> Magnitude of "Waste"
        excess = np.maximum(0, diff)
        
        # 4. Compute Squared Euclidean Norms per pair
        # Shape: (K, N)
        dist_deficit_sq = np.sum(deficit**2, axis=2)
        dist_excess_sq = np.sum(excess**2, axis=2)
        
        # 5. Compute Gaussian Score (0 to 1) using passed parameters
        suitability_matrix = np.exp(-(lambda_mismatch * dist_deficit_sq + lambda_waste * dist_excess_sq))
        
        # Cost is inverse of suitability
        cost_matrix = 1.0 - suitability_matrix
        
        return cost_matrix, suitability_matrix
    
    def assign_tasks_batch(self, tasks: List[Task], 
                          worker_states: List[WorkerState],
                          cost_matrix: np.ndarray,
                          suitability_matrix: np.ndarray,
                          mode: str = 'DUAL',
                          min_score: float = 0.0) -> List[Optional[Assignment]]:
        """
        Assign multiple tasks arriving at the same time slot
        
        Args:
            tasks: List of tasks to assign
            worker_states: Current states of all workers [N]
            cost_matrix: Cost matrix [K, N]
            suitability_matrix: Suitability matrix [K, N]
            mode: Supports 'BLIND', 'SMART', and 'DUAL' modes.
            min_score: Threshold for admission control. Scores below this are left unassigned.
        
        Returns:
            List of assignments (Optional, can be None if unassigned)
        """
        K = len(tasks)
        N = len(worker_states)
        assignments = [None] * K
        
        # Extract vectors for vectorized calculation
        # Shape: (N,)
        sigmas = np.array([w.sigma for w in worker_states])
        rs = np.array([w.r for w in worker_states])
        qs = np.array([w.q for w in worker_states])     # Physical Queue
        q_bars = np.array([w.q_bar for w in worker_states]) # Virtual Queue
        phis = self.phi
        
        # Track assignments to prevent double-booking tasks
        unassigned_tasks = set(range(K))
        
        # Clone dynamic states for the batch simulation
        current_qs = qs.copy()
        current_q_bars = q_bars.copy()

        # ── Build full score matrix ONCE (K×N) ──────────────────────────────
        # After this, only the column for the assigned worker is updated
        # incrementally on each iteration — O(K) per iteration instead of O(K×N).
        base_utility = sigmas * rs  # (N,)

        if mode == 'BLIND':
            # Score = (σ·r) − q  [task-independent, so broadcast directly]
            scores = np.tile((base_utility - current_qs)[np.newaxis, :], (K, 1))

        elif mode == 'SMART':
            # Score = (σ·r·S) − q
            scores = (base_utility[np.newaxis, :] * suitability_matrix) - current_qs[np.newaxis, :]

        elif mode == 'DUAL':
            # Score = (σ·r) − q − C·(Φ + q̄)
            vq_penalty = cost_matrix * (phis + current_q_bars)[np.newaxis, :]
            scores = base_utility[np.newaxis, :] - current_qs[np.newaxis, :] - vq_penalty

        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Mask rows that are already assigned (stays at -inf throughout)
        assigned_mask = np.zeros(K, dtype=bool)  # True = already assigned

        # --- Greedy Loop (incremental updates) ---
        for _ in range(K):
            if not unassigned_tasks:
                break

            # 1. Find global max among unassigned rows
            # Temporarily mask assigned rows before argmax
            masked_scores = scores.copy()
            masked_scores[assigned_mask, :] = -np.inf

            best_idx_flat = np.argmax(masked_scores)
            best_t_idx, best_w_idx = np.unravel_index(best_idx_flat, scores.shape)

            # --- ADMISSION CONTROL ---
            max_score = masked_scores[best_t_idx, best_w_idx]
            if max_score < min_score:
                break

            # 2. Create Assignment
            task = tasks[best_t_idx]
            cost = cost_matrix[best_t_idx, best_w_idx]
            suitability = suitability_matrix[best_t_idx, best_w_idx]

            assignments[best_t_idx] = Assignment(
                task_id=task.id,
                worker_id=best_w_idx,
                cost=cost,
                effective_cost=-max_score,
                task_suitability=suitability,
                task_requirements=task.requirements.copy(),
                ttl=task.ttl,
                arrival_time=task.arrival_time
            )

            # 3. Mark task as assigned
            unassigned_tasks.remove(best_t_idx)
            assigned_mask[best_t_idx] = True

            # 4. Incremental score update — only update column best_w_idx (O(K))
            #    The assigned worker's queue state changed; all other columns unchanged.
            current_qs[best_w_idx] += 1
            if mode == 'DUAL':
                current_q_bars[best_w_idx] += cost

            # Recompute scores[:, best_w_idx] only
            w = best_w_idx
            if mode == 'BLIND':
                scores[:, w] = base_utility[w] - current_qs[w]

            elif mode == 'SMART':
                scores[:, w] = base_utility[w] * suitability_matrix[:, w] - current_qs[w]

            elif mode == 'DUAL':
                scores[:, w] = (base_utility[w]
                                - current_qs[w]
                                - cost_matrix[:, w] * (phis[w] + current_q_bars[w]))

        return assignments
    
    def apply_assignments(self, assignments: List[Assignment]):
        """
        Apply assignments and update queue states
        """
        for assignment in assignments:
            w = assignment.worker_id
            self.q[w] += 1
            self.q_bar[w] += assignment.cost
            
            # Calculate absolute expiry time
            expiry_time = self.current_time + assignment.ttl
            
            # Add task to worker's queue
            task_in_queue = TaskInQueue(
                task_id=assignment.task_id,
                cost=assignment.cost,
                task_suitability=assignment.task_suitability,
                requirements=assignment.task_requirements,
                expiry_time=expiry_time, 
                arrival_time=assignment.arrival_time
            )
            self.worker_queues[w].append(task_in_queue)
        
        self.stats['assignments'].append(assignments)
    
    def attempt_completions(self, worker_states: List[WorkerState], 
                          congestion_alpha: float = 0.0) -> List[Tuple[int, int, float, bool, int]]:
        """
        Simulate task completion attempts for all workers during a single time slot.
        """
        completions = []
        
        for w_state in worker_states:
            w = w_state.id
            
            # If worker has tasks in queue
            if len(self.worker_queues[w]) > 0:
                task = self.worker_queues[w][0]
                
                # Compute completion probability
                current_q_len = len(self.worker_queues[w])
                efficiency = 1.0 / (1.0 + congestion_alpha * current_q_len)
                completion_prob = w_state.r * task.task_suitability * efficiency
                
                # Attempt completion
                success = np.random.rand() < completion_prob
                
                if success:
                    completed_task = self.worker_queues[w].popleft()
                    completions.append((w, completed_task.task_id, 
                                      completed_task.cost, True, completed_task.arrival_time))
                else:
                    completions.append((w, task.task_id, task.cost, False, task.arrival_time))
        
        return completions
    
    def update_reliability(self, worker_id: int, success: bool) -> float:
        """
        Calculate and return Exponential Moving Average for worker reliability.
        Does NOT increment attempt/success counts (handled in process_completions).
        """
        beta = 0.9  # Weight for historical reliability
        outcome = 1.0 if success else 0.0
        old_reliability = self.reliability_history[worker_id][-1] if self.reliability_history[worker_id] else 0.5
        new_reliability = beta * old_reliability + (1 - beta) * outcome
        new_reliability = max(0.0, min(1.0, new_reliability))
        self.reliability_history[worker_id].append(new_reliability)
        return new_reliability
    
    def process_completions(self, completions: List[Tuple[int, int, float, bool, int]],
                          worker_states: List[WorkerState]):
        """
        Process task completions, update stats, queue states, and write back dynamic reliability.
        """
        current_slot_qualities = []
        current_slot_times = []
        
        for worker_id, task_id, cost, success, arrival_time in completions:
            self.completion_attempts[worker_id] += 1
            
            if success:
                self.successful_completions[worker_id] += 1
                self.q[worker_id] = max(0, self.q[worker_id] - 1)
                self.q_bar[worker_id] = max(0, self.q_bar[worker_id] - cost)
                
                suitability = 1.0 - cost
                current_slot_qualities.append(suitability)

                duration = self.current_time - arrival_time
                current_slot_times.append(duration) 
                
            # Dynamic reliability update is disabled to isolate queueing effects;
            # worker reliability r_w is held fixed throughout the simulation.
            # Uncomment the two lines below to enable EMA-based reliability tracking.
            # new_r = self.update_reliability(worker_id, success)
            # worker_states[worker_id].r = new_r
        
        if current_slot_qualities:
            self.stats['avg_completion_quality'].append(np.mean(current_slot_qualities))
        else:
            self.stats['avg_completion_quality'].append(np.nan)

        if current_slot_times:
            self.stats['avg_completion_time'].append(np.mean(current_slot_times))
        else:
            self.stats['avg_completion_time'].append(np.nan)

    def process_expirations(self):
        """
        Remove tasks that have exceeded their TTL, both in Worker Queues and Global Queue.
        """
        worker_failed_count = 0
        global_expired_count = 0
        
        # 1. Check Worker Queues
        for w in range(self.num_workers):
            new_queue = deque()
            while self.worker_queues[w]:
                task = self.worker_queues[w].popleft()
                if task.expiry_time > self.current_time:
                    new_queue.append(task)
                else:
                    worker_failed_count += 1
                    self.q[w] = max(0, self.q[w] - 1)
                    self.q_bar[w] = max(0, self.q_bar[w] - task.cost)
            
            self.worker_queues[w] = new_queue
            self.q[w] = len(self.worker_queues[w])
            
        # 2. Check Global Waiting Queue
        new_global_queue = deque()
        while self.global_queue:
            task = self.global_queue.popleft()
            if (task.arrival_time + task.ttl) > self.current_time:
                new_global_queue.append(task)
            else:
                global_expired_count += 1
                wait_time = self.current_time - task.arrival_time
                self.stats['expiry_wait_times'].append(wait_time)
                
        self.global_queue = new_global_queue

        # Stats Update
        total_expired = worker_failed_count + global_expired_count
        self.stats['worker_failure_counts'].append(worker_failed_count)
        self.stats['global_expiry_counts'].append(global_expired_count)
        self.stats['cumulative_worker_failed'] += worker_failed_count
        self.stats['cumulative_global_expired'] += global_expired_count
        self.stats['cumulative_expired'] += total_expired
        
        total_completed_slot = sum(1 for c in self.stats.get('last_completions', []) if c[3])
        total_events = total_completed_slot + total_expired
        rate = (total_expired / total_events) if total_events > 0 else 0.0
        self.stats['expiry_rate'].append(rate)
    
    def step(self, tasks: List[Task], worker_states: List[WorkerState],
             mode: str = 'DUAL', lambda_mismatch: float = 5.0,
             congestion_alpha: float = 0.0):
        """
        Execute one time slot of the algorithm
        """
        self.global_queue.extend(tasks)

        # This acts as the sole authority on expiry accounting and ensures 
        # workers don't waste attempts on dead tasks.
        self.process_expirations()
        
        # Use a large batch size limit (10x N) to prevent artificial bottlenecks during storms
        batch_size = min(len(self.global_queue), self.num_workers * 10)
        tasks_to_process = list(itertools.islice(self.global_queue, 0, batch_size))
        
        assignments = []
        if tasks_to_process:
            cost_matrix, suitability_matrix = self.compute_cost_matrix(
                tasks_to_process, worker_states, lambda_mismatch=lambda_mismatch
            )
            
            # Baselines use unconstrained assignment (min_score = -inf) so that
            # performance differences are attributable solely to the virtual queue,
            # not to the admission control threshold.
            min_score = 0.0 if mode == 'DUAL' else -np.inf
            
            assignments_batch = self.assign_tasks_batch(
                tasks_to_process, worker_states, 
                cost_matrix, suitability_matrix,
                mode=mode,
                min_score=min_score 
            )
            
            valid_assignments = []
            for i, assignment in enumerate(assignments_batch):
                if assignment is not None:
                    valid_assignments.append(assignment)
                    task = tasks_to_process[i]
                    wait_time = self.current_time - task.arrival_time
                    self.stats['assignment_wait_times'].append(wait_time)

            if valid_assignments:
                self.apply_assignments(valid_assignments)
                assigned_ids = {a.task_id for a in valid_assignments}
                self.global_queue = deque([t for t in self.global_queue if t.id not in assigned_ids])
                assignments = valid_assignments

        obj_value = 0
        for assignment in assignments:
            w = assignment.worker_id
            w_state = worker_states[w]
            obj_value += (w_state.sigma * w_state.r - w_state.q - 
                         assignment.cost * (self.phi[w] + w_state.q_bar))

        # Attempt completions (Now safely operating on a pre-cleaned queue)
        completions = self.attempt_completions(worker_states, congestion_alpha=congestion_alpha)
        self.stats['last_completions'] = completions
        
        # Process completions
        self.process_completions(completions, worker_states)
        
        # Record statistics
        self.stats['time_slots'].append(self.current_time)
        self.stats['q_history'].append(self.q.copy())
        self.stats['q_bar_history'].append(self.q_bar.copy())
        self.stats['objective_values'].append(obj_value)
        self.stats['avg_queue_length'].append(np.mean(self.q))
        self.stats['avg_cost_queue'].append(np.mean(self.q_bar))
        
        if assignments:
            self.stats['avg_task_suitability'].append(np.mean([a.task_suitability for a in assignments]))
        else:
            self.stats['avg_task_suitability'].append(np.nan)
        
        for w in range(self.num_workers):
            self.stats['reliability_history'][w].append(self.reliability_history[w][-1])
        
        self.current_time += 1
        
    def get_statistics(self) -> Dict:
        return self.stats
    
    def compute_time_averaged_objective(self) -> float:
        if len(self.stats['objective_values']) == 0:
            return 0.0
        return np.mean(self.stats['objective_values'])

# Simulation

SCENARIOS = {
    "Minority": 0.2,
    "Average": 0.5,
    "Majority": 0.8
}

def simulate_system(num_workers=20, skill_dim=10,
                   num_time_slots=100, phi_value=30.0, alpha=0.5,
                   mode='DUAL', ttl_range=(60, 120),
                   worker_spec_ratio=0.5, task_spec_ratio=0.5,
                   lambda_mismatch=5.0,
                   congestion_alpha=0.0,
                   verbose=False):
    """
    Simulate the task assignment system with realistic generation features
    """
    phi = np.ones(num_workers) * phi_value
    system = OnlineLyapunovAssignment(num_workers, skill_dim, phi, alpha)

    num_archetypes = max(3, skill_dim // 3)
    archetype_centers = []
    for _ in range(num_archetypes):
        center = np.random.uniform(0.1, 0.3, skill_dim)
        dominant_indices = np.random.choice(skill_dim, size=3, replace=False)
        center[dominant_indices] = np.random.uniform(0.7, 1.0, 3)
        archetype_centers.append(center)
    
    worker_skillsets = []
    for w in range(num_workers):
        is_archetype = np.random.rand() < worker_spec_ratio
        if is_archetype:
            arch_idx = np.random.randint(0, num_archetypes)
            base_skill = archetype_centers[arch_idx]
            noise = np.random.normal(0, 0.05, skill_dim)
            skillset = np.clip(base_skill + noise, 0.0, 1.0)
        else:
            skillset = np.random.uniform(0.3, 0.5, skill_dim)
        worker_skillsets.append(skillset)
    
    worker_states = []
    for w in range(num_workers):
        initial_reliability = 0.6 + 0.1 * np.random.rand()
        worker_state = WorkerState(
            id=w,
            q=0,
            q_bar=0,
            sigma=100.0, 
            r=initial_reliability,
            phi=phi[w],
            skillset=worker_skillsets[w]
        )
        worker_states.append(worker_state)
        system.reliability_history[w].append(initial_reliability)

    global_task_counter = 0
    mmpp_state = 0 
    lambda_calm = 20
    lambda_storm = 50 
    p_calm_to_storm = 0.05
    p_storm_to_calm = 0.1 
    
    if task_spec_ratio < 0.3: 
        zipf_alpha = 0.5
    elif task_spec_ratio < 0.7: 
        zipf_alpha = 1.0
    else: 
        zipf_alpha = 2.0

    ranks = np.arange(1, skill_dim + 1)
    weights = 1 / (ranks ** zipf_alpha)
    zipf_probs = weights / np.sum(weights)
    
    for t in range(num_time_slots):
        if mmpp_state == 0:
            if np.random.rand() < p_calm_to_storm: 
                mmpp_state = 1
        else:
            if np.random.rand() < p_storm_to_calm: 
                mmpp_state = 0
        
        current_lambda = lambda_storm if mmpp_state == 1 else lambda_calm
        num_tasks_this_slot = np.random.poisson(current_lambda)
        
        tasks = []
        for i in range(num_tasks_this_slot):
            primary_skill_idx = np.random.choice(skill_dim, p=zipf_probs)
            requirements = np.random.uniform(0.0, 0.1, skill_dim)
            requirements[primary_skill_idx] = np.random.uniform(0.8, 1.0)
            ttl = np.random.randint(ttl_range[0], ttl_range[1])
            
            task = Task(
                id=global_task_counter,
                arrival_time=t,
                requirements=requirements,
                ttl=ttl
            )
            tasks.append(task)
            global_task_counter += 1
        
        for w in range(num_workers):
            worker_states[w].q = system.q[w]
            worker_states[w].q_bar = system.q_bar[w]
        
        system.step(tasks, worker_states, mode=mode, lambda_mismatch=lambda_mismatch, congestion_alpha=congestion_alpha)
    
    return system, worker_states

def fmt(mean_val, std_val, is_large=False):
    """Format metrics with Mean ± Std for the table"""
    if is_large:
        return f"{mean_val/1000:.2f}k±{std_val/1000:.2f}k"
    return f"{mean_val:.2f}±{std_val:.2f}"

def run_3x3_scenarios():
    levels = ["Minority", "Average", "Majority"]
    modes = [("BLIND", "Blind SMVM"), ("SMART", "Smart SMVM"), ("DUAL", "Dual-Queue")]
    N_SEEDS = 5
    NUM_SLOTS = 2000 # Default quick-run value; set to 10000 to replicate paper results
    
    print(f"Running across {N_SEEDS} seeds for {NUM_SLOTS} slots per simulation...")
    print(f"{'Tasks':<8} | {'Workers':<8} | {'Algorithm':<12} | {'Quality':<12} | {'AsgnWait':<12} | {'Time':<12} | {'Queue':<12} | {'Throughput':<14} | {'Unassigned':<14} | {'Failed':<14}")
    print("-" * 145)

    for t_level in levels:
        for w_level in levels:
            t_ratio = SCENARIOS[t_level] 
            w_ratio = SCENARIOS[w_level] 
            
            for mode_key, mode_name in modes:
                metrics = {
                    'qual': [], 'wait': [], 'time': [], 'q_len': [], 
                    'thru': [], 'unassign': [], 'failed': []
                }
                
                for seed in range(42, 42 + N_SEEDS):
                    np.random.seed(seed)
                    sys, _ = simulate_system(
                        num_workers=100, num_time_slots=NUM_SLOTS, 
                        worker_spec_ratio=w_ratio, task_spec_ratio=t_ratio,
                        ttl_range=(150, 300), phi_value=25.0,
                        lambda_mismatch=2.0, congestion_alpha=0.05,
                        mode=mode_key, verbose=False
                    )
                    
                    metrics['qual'].append(np.nanmean(sys.stats['avg_completion_quality']))
                    metrics['wait'].append(np.mean(sys.stats['assignment_wait_times']) if sys.stats['assignment_wait_times'] else 0.0)
                    metrics['time'].append(np.nanmean(sys.stats['avg_completion_time']))
                    metrics['q_len'].append(np.mean(sys.stats['avg_queue_length']))
                    metrics['thru'].append(sum(sys.successful_completions.values()))
                    metrics['unassign'].append(sys.stats['cumulative_global_expired'])
                    metrics['failed'].append(sys.stats['cumulative_worker_failed'])

                # Compute Aggregates
                q_mn, q_sd = np.mean(metrics['qual']), np.std(metrics['qual'])
                w_mn, w_sd = np.mean(metrics['wait']), np.std(metrics['wait'])
                t_mn, t_sd = np.mean(metrics['time']), np.std(metrics['time'])
                ql_mn, ql_sd = np.mean(metrics['q_len']), np.std(metrics['q_len'])
                th_mn, th_sd = np.mean(metrics['thru']), np.std(metrics['thru'])
                u_mn, u_sd = np.mean(metrics['unassign']), np.std(metrics['unassign'])
                f_mn, f_sd = np.mean(metrics['failed']), np.std(metrics['failed'])
                
                print(f"{t_level:<8} | {w_level:<8} | {mode_name:<12} | "
                      f"{fmt(q_mn, q_sd):<12} | {fmt(w_mn, w_sd):<12} | {fmt(t_mn, t_sd):<12} | "
                      f"{fmt(ql_mn, ql_sd):<12} | {fmt(th_mn, th_sd, True):<14} | "
                      f"{fmt(u_mn, u_sd, True):<14} | {fmt(f_mn, f_sd, True):<14}")
            print("-" * 145)

if __name__ == "__main__":
    run_3x3_scenarios()