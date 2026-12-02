from ...gnn.inference import GraphPredictor
from ..explainability import atom_sensitivity


class GNNPredictor:
    def __init__(self, folder):
        self.model = GraphPredictor.load(folder)

    def predict(self, molecules):
        graphs = self.model.prepare([m.canonical for m in molecules])
        return self.model.predict(graphs)

    def explain(self, molecule):
        graph = self.model.prepare([molecule.canonical])[0]
        return atom_sensitivity(self.model.model, graph)
