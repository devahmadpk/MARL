import numpy as np

"""2D swarm simulation with flocking/pursuit physics, rogues, and communication dropouts."""

NUM_CHILDREN = 5
COMM_RANGE = 200.0
WORLD_SIZE = 600.0
DT = 0.1
MAX_SPEED = 60.0
MAX_FORCE = 30.0

DRONE_ROLES = {
    'mothership': {'id': 0, 'obs_range': WORLD_SIZE, 'speed': 25.0},
    'child':      {'id': 1, 'obs_range': COMM_RANGE,  'speed': 40.0},
    'rogue':      {'id': 2, 'obs_range': COMM_RANGE,  'speed': 50.0}
}

class Drone:
    def __init__(self, drone_id, role, position=None):
        self.id = drone_id
        self.role = role
        self.position = position if position is not None else np.random.uniform(50, WORLD_SIZE - 50, 2)
        self.velocity = np.random.uniform(-10, 10, 2)
        self.acceleration = np.zeros(2)
        self.alive = True
        self.comm_dropout = False  # for resilience demo
        self.mission_target = None
        self.anomaly_score = 0.0
        self.attention_weights = {}  # edge attention from GNN

    def to_dict(self):
        return {
            'id': self.id,
            'role': self.role,
            'position': self.position.tolist(),
            'velocity': self.velocity.tolist(),
            'alive': self.alive,
            'comm_dropout': self.comm_dropout,
            'anomaly_score': float(self.anomaly_score),
            'attention_weights': {str(k): float(v) for k, v in self.attention_weights.items()}
        }

class Environment:
    def __init__(self):
        self.drones = []
        self.mission_mode = 'flocking'  # flocking | pursuit | search
        self.mission_target = np.array([WORLD_SIZE / 2, WORLD_SIZE / 2], dtype=float)
        self.messages = []  # {from, to, content, ttl}
        self.step_count = 0
        self.next_id = NUM_CHILDREN + 1
        self._init_swarm()

    def _init_swarm(self):
        # Initialize one mothership at center and children around it in a noisy radial layout.
        ms = Drone(0, 'mothership', np.array([WORLD_SIZE/2, WORLD_SIZE/2], dtype=float))
        self.drones.append(ms)
        for i in range(1, NUM_CHILDREN + 1):
            angle = 2 * np.pi * i / NUM_CHILDREN
            radius = np.random.uniform(80, 180)
            pos = np.array([
                np.clip(WORLD_SIZE/2 + radius * np.cos(angle), 50, WORLD_SIZE-50),
                np.clip(WORLD_SIZE/2 + radius * np.sin(angle), 50, WORLD_SIZE-100)
            ])
            vel = np.random.uniform(-20, 20, 2)
            d = Drone(i, 'child', pos)
            d.velocity = vel
            self.drones.append(d)

    def add_drone(self, role='child', position=None):
        d = Drone(self.next_id, role, position)
        self.drones.append(d)
        self.next_id += 1
        return d.id

    def add_rogue(self):
        pos = np.random.uniform(50, WORLD_SIZE - 50, 2)
        return self.add_drone('rogue', pos)

    def send_message(self, from_id, to_id, content):
        self.messages.append({'from': from_id, 'to': to_id, 'content': content, 'ttl': 30})

    def broadcast_from_mothership(self, content):
        for d in self.drones:
            if d.role != 'mothership' and d.alive:
                self.send_message(0, d.id, content)

    def toggle_dropout(self, drone_id):
        for d in self.drones:
            if d.id == drone_id:
                d.comm_dropout = not d.comm_dropout

    def get_neighbors(self, drone):
        if drone.comm_dropout:
            return []
        neighbors = []
        for other in self.drones:
            if other.id == drone.id or not other.alive or other.comm_dropout:
                continue
            dist = np.linalg.norm(drone.position - other.position)
            obs = DRONE_ROLES[drone.role]['obs_range']
            if dist < obs:
                neighbors.append((other, dist))
        return neighbors

    def _limit(self, v, max_val):
        n = np.linalg.norm(v)
        return v / n * max_val if n > max_val else v

    def _steer(self, drone, neighbors):
        if not neighbors:
            return np.zeros(2)

        sep = np.zeros(2)
        ali = np.zeros(2)
        coh = np.zeros(2)

        for other, dist in neighbors:
            if dist < 40:
                # Separation uses direction-only repulsion; distance weight increases penalty when too close.
                diff = drone.position - other.position
                sep += diff / (dist + 1e-5)
            ali += other.velocity
            coh += other.position

        n = len(neighbors)
        sep = self._limit(sep, MAX_FORCE) * 1.5
        ali = self._limit(ali / n - drone.velocity, MAX_FORCE)
        coh = self._limit(coh / n - drone.position, MAX_FORCE) * 0.8

        return sep + ali + coh

    def _pursuit_steer(self, drone):
        diff = self.mission_target - drone.position
        dist = np.linalg.norm(diff)
        if dist < 10:
            return np.zeros(2)
        return self._limit(diff / dist * MAX_SPEED - drone.velocity, MAX_FORCE)

    def step(self, gnn_actions=None):
        self.step_count += 1
        self.messages = [m for m in self.messages if m['ttl'] > 0]
        for m in self.messages:
            m['ttl'] -= 1

        for drone in self.drones:
            if not drone.alive:
                continue

            if drone.role == 'mothership':
                positions = [d.position for d in self.drones if d.alive and d.role == 'child']
                if positions:
                    centroid = np.mean(positions, axis=0)
                    diff = centroid - drone.position
                    dist = np.linalg.norm(diff)
                    if dist > 1:
                        drone.velocity += diff / dist * 2.0
                drone.velocity = self._limit(drone.velocity, 25.0)

            else:
                neighbors = self.get_neighbors(drone)
                spd = DRONE_ROLES[drone.role]['speed']

                if drone.role == 'rogue':
                    drone.velocity += np.random.uniform(-15, 15, 2) * DT
                elif self.mission_mode == 'flocking':
                    drone.velocity += self._steer(drone, neighbors) * DT
                elif self.mission_mode in ('pursuit', 'search'):
                    drone.velocity += (
                        self._pursuit_steer(drone) +
                        self._steer(drone, neighbors) * 0.5
                    ) * DT

                # GNN action — strictly clamped
                if gnn_actions and drone.id in gnn_actions:
                    action = np.clip(np.array(gnn_actions[drone.id]), -5.0, 5.0)
                    drone.velocity += action * DT

                drone.velocity = self._limit(drone.velocity, spd)

            # Move
            drone.position += drone.velocity * DT

            # Hard wall bounce — correct physics
            # Position correction happens before reflection to prevent wall clipping artifacts.
            if drone.position[0] < 30:
                drone.position[0] = 30
                drone.velocity[0] = abs(drone.velocity[0])  # always right

            if drone.position[0] > WORLD_SIZE - 30:
                drone.position[0] = WORLD_SIZE - 30
                drone.velocity[0] = -abs(drone.velocity[0])  # always left

            if drone.position[1] < 30:
                drone.position[1] = 30
                drone.velocity[1] = abs(drone.velocity[1])  # always down

            if drone.position[1] > WORLD_SIZE - 30:
                drone.position[1] = WORLD_SIZE - 30
                drone.velocity[1] = -abs(drone.velocity[1])  # always up

    def get_state(self):
        return {
            'drones': [d.to_dict() for d in self.drones],
            'messages': list(self.messages[-10:]),
            'mission_mode': self.mission_mode,
            'mission_target': self.mission_target.tolist(),
            'step': self.step_count
        }