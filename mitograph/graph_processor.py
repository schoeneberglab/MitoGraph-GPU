import pandas as pd

class GraphProcessor:
    def __init__(self, original_graph, mito_object):
        """
        Initializes the GraphProcessor with the graph data and mito_object.

        Args:
            original_graph: The input graph containing vertex and edge data.
            mito_object: An object containing metadata including FileName for saving results.
        """

        # Remove isolated (degree=0) vertices that causes issues for graph construction
        isolated = [v.index for v in original_graph.vs if original_graph.degree(v.index) == 0]
        if isolated:
            # print(f"[GraphProcessor] Removing {len(isolated)} isolated vertices (degree 0).")
            original_graph.delete_vertices(isolated)

        self.graph = original_graph
        self.mito_object = mito_object
        self.junctions = self._initialize_junctions()
        self.classic_graph_edges = []
        self.full_length_graph_edges = []
        self.skeleton_edge_sequences = []
        self.visited = set()
        self.current_junc_index = 0
        self.line_id = -1

    def _initialize_junctions(self):
        """
        Identifies and initializes junction vertices with their degrees.

        Returns:
            List of tuples containing degree and vertex index for each junction.
        """
        return [(self.graph.degree(v.index), v.index) for v in self.graph.vs if v["junction"]]

    def _update_junctions(self, index):
        """
        Decrements the degree of a junction by 1.

        Args:
            index: Index of the junction in the list.
        """
        deg, vertex = self.junctions[index]
        self.junctions[index] = (deg - 1, vertex)

    def _process_stack(self, vertex, line_id):
        """
        Performs a depth-first traversal starting from a given vertex to process edges.

        Args:
            vertex: The starting vertex for traversal.
            line_id: Identifier for the current line being processed.
        """
        stack = [(vertex, 0)]
        prev_vertex = -1
        point_id = -1
        vertex_sequence = []

        while stack:
            point_id += 1
            current_vertex, current_distance = stack.pop()
            neighbor = self._find_unvisited_neighbor(current_vertex, prev_vertex)

            if neighbor is None:
                self._rollback(point_id)
                break

            edge_weight = self.graph.es[self.graph.get_eid(current_vertex, neighbor)]['distance']
            total_distance = current_distance + edge_weight
            self._add_full_length_edge(line_id, point_id, current_vertex)
            vertex_sequence.append(current_vertex)

            if neighbor < len(self.junctions):
                self._handle_junction_neighbor(vertex_sequence, point_id, neighbor, total_distance)
                break

            self.visited.add(neighbor)
            prev_vertex = current_vertex
            stack.append((neighbor, total_distance))

    def _find_unvisited_neighbor(self, current_vertex, prev_vertex):
        """
        Finds the first unvisited neighbor of the current vertex.

        Args:
            current_vertex: The vertex whose neighbors are being checked.
            prev_vertex: The previous vertex visited (to avoid backtracking).

        Returns:
            The first unvisited neighbor vertex index, or None if no such neighbor exists.
        """
        for neighbor in self.graph.neighbors(current_vertex):
            if neighbor != current_vertex and neighbor not in self.visited and prev_vertex != neighbor:
                return neighbor
        return None

    def _rollback(self, point_id):
        """
        Rolls back the line and point indices if traversal is incomplete.

        Args:
            line_id: Identifier for the current line.
            point_id: Identifier for the current point.
        """
        self.line_id -= 1
        if point_id != 0:
            self.full_length_graph_edges = self.full_length_graph_edges[:-point_id]

    def _add_full_length_edge(self, line_id, point_id, vertex):
        """
        Adds an edge to the full-length graph edges list.

        Args:
            line_id: Identifier for the current line.
            point_id: Identifier for the current point.
            vertex: The vertex being processed.
        """
        coord = self.graph.vs["coordinate"][vertex]
        width = self.graph.vs["width"][vertex]
        intensity = self.graph.vs["intensity"][vertex]
        self.full_length_graph_edges.append((line_id, point_id, *coord, width, intensity))

    def _handle_junction_neighbor(self, vertex_sequence, point_id, neighbor, total_distance):
        """
        Processes a neighboring junction vertex.

        Args:
            vertex_sequence: Sequence of vertices in the current traversal.
            point_id: Identifier for the current point.
            neighbor: The neighboring junction vertex.
            total_distance: Accumulated distance to the neighbor.
        """
        self.classic_graph_edges.append((vertex_sequence[0], neighbor, total_distance))
        self._update_junctions(neighbor)
        vertex_sequence.append(neighbor)
        self.skeleton_edge_sequences.append(point_id + 2)
        self.skeleton_edge_sequences.extend(vertex_sequence)
        self._add_full_length_edge(self.line_id, point_id + 1, neighbor)

    def process_graph(self):
        """
        Processes the graph to identify and traverse all junctions and edges.
        """
        while self.current_junc_index < len(self.junctions):
            deg, vertex = self.junctions[self.current_junc_index]
            if deg <= 0:
                self.current_junc_index += 1
                continue

            self._update_junctions(self.current_junc_index)
            self.line_id += 1
            self._process_stack(vertex, self.line_id)

    def save_results(self):
        """
        Saves the results of the graph processing to files.
        """
        self._save_junction_nodes()
        self._save_junction_edges()
        self._save_full_graph_edges()

    def _save_junction_nodes(self):
        """
        Saves the coordinates of junction nodes to a .coo file.
        """
        junction_nodes = pd.DataFrame(self.graph.vs["coordinate"][:len(self.junctions)])
        junction_nodes = junction_nodes.applymap(lambda x: round(x, 6) if isinstance(x, float) else x)
        junction_nodes.to_csv(self.mito_object.FileName + ".coo", sep="\t", header=False, index=False)

    def _save_junction_edges(self):
        """
        Saves the edges between junction nodes to a .gnet file.
        """
        junction_edges = pd.DataFrame(self.classic_graph_edges, columns=["source", "target", "distance"])
        junction_edges.to_csv(self.mito_object.FileName + ".gnet", sep="\t", header=[len(self.classic_graph_edges), None, None], index=False)

    def _save_full_graph_edges(self):
        """
        Saves the full graph edges to a .txt file.
        """
        full_graph_edges = pd.DataFrame(
            self.full_length_graph_edges,
            columns=["line_id", "point_id", "x", "y", "z", "width_(um)", "pixel_intensity"]
        )
        full_graph_edges = full_graph_edges.applymap(lambda x: round(x, 6) if isinstance(x, float) else x)
        full_graph_edges.to_csv(self.mito_object.FileName + ".txt", sep="\t", header=True, index=False)

    def generate_edge_sequences(self):
        """
        Processes the graph, saves results, and returns skeleton edge sequences.

        Returns:
            List of skeleton edge sequences generated from the graph.
        """
        self.process_graph()
        self.save_results()
        return self.skeleton_edge_sequences

# Usage:
# processor = GraphProcessor(original_graph, mito_object)
# skeleton_edge_sequences = processor.generate_edge_sequences()
