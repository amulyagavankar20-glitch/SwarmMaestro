class FakeEdge:
    def __init__(self, halted, waiting):
        self.halted = halted
        self.waiting = waiting

    def getLastStepHaltingNumber(self, edge_id):
        return self.halted.get(edge_id, 0.0)

    def getWaitingTime(self, edge_id):
        return self.waiting.get(edge_id, 0.0)


class FakeTrafficLight:
    def __init__(self):
        self.set_state = None
        self.set_duration = None

    def setRedYellowGreenState(self, tls_id, state):
        self.set_state = (tls_id, state)

    def setPhaseDuration(self, tls_id, duration):
        self.set_duration = (tls_id, duration)


class FakeTraci:
    def __init__(self):
        self.edge = FakeEdge(
            halted={"N_in": 5, "S_in": 3, "E_in": 2, "W_in": 4},
            waiting={"N_in": 25.0, "S_in": 15.0, "E_in": 10.0, "W_in": 20.0},
        )
        self.trafficlight = FakeTrafficLight()
        self.time = 0
        self.started = []
        self.closed = 0

    def start(self, args, label=None):
        self.started.append((args, label))
        self.time = 0

    def close(self):
        self.closed += 1

    def simulationStep(self):
        self.time += 1
        for edge_id in self.edge.halted:
            self.edge.waiting[edge_id] += float(self.edge.halted[edge_id])