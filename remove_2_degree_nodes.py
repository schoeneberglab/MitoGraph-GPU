import igraph as ig

def remove_degree_two_preserve_paths(graph):
    """
    Removes degree-2 vertices while maintaining connectivity and summing path weights.
    
    Parameters:
        graph (igraph.Graph): Input graph with 'weight' edge attribute
        
    Returns:
        igraph.Graph: New graph without degree-2 vertices, preserving connectivity
    """
    # Ensure we have weights
    if 'weight' not in graph.edge_attributes():
        graph.es['weight'] = [1.0] * graph.ecount()
    
    # Get non-degree-2 vertices
    important_vertices = [v.index for v in graph.vs if graph.degree(v.index) != 2]
    
    # Get all shortest paths between important vertices
    new_edges = set()
    for i, start in enumerate(important_vertices):
        # Only need to check paths to vertices we haven't processed yet
        paths = graph.get_all_shortest_paths(
            start,
            to=important_vertices[i+1:],
            weights='weight'
        )
        
        for path in paths:
            if len(path) > 1:  # If there's a path
                # Calculate total weight along the path
                path_weight = sum(
                    graph.es[graph.get_eid(path[j], path[j+1])]['weight']
                    for j in range(len(path)-1)
                )
                # Add edge with total path weight
                # Sort vertices to avoid duplicates
                edge = tuple(sorted([path[0], path[-1]]) + [path_weight])
                new_edges.add(edge)
    
    # Create new graph with important vertices
    new_graph = ig.Graph(len(important_vertices))
    
    # Create mapping for easier reference
    vertex_map = {old: new for new, old in enumerate(important_vertices)}
    
    # Add edges with weights
    if new_edges:
        edges = [(vertex_map[e[0]], vertex_map[e[1]]) for e in new_edges]
        weights = [e[2] for e in new_edges]
        new_graph.add_edges(edges)
        new_graph.es['weight'] = weights
    
    return new_graph, {v: important_vertices[v] for v in range(len(important_vertices))}

# Example and testing
def test_with_example():
    # Create test graph
    g = ig.Graph()
    g.add_vertices(7)
    
    # Create edges where vertices 2, 4, 5 have degree 2
    edges = [
        (0, 1, 2.0),   # Direct connection
        (1, 2, 3.0),   # Through degree-2 vertex 2
        (2, 3, 2.0),   # to vertex 3
        (3, 4, 1.0),   # Through degree-2 vertex 4
        (4, 5, 2.0),   # and degree-2 vertex 5
        (5, 6, 3.0),   # to vertex 6
        (0, 6, 10.0)   # Alternative direct path
    ]
    
    g.add_edges([(e[0], e[1]) for e in edges])
    g.es['weight'] = [e[2] for e in edges]
    
    print("Original graph:")
    print("Vertices:", g.vcount())
    print("Edges:", g.get_edgelist())
    print("Weights:", g.es['weight'])
    print("Degrees:", g.degree())
    
    # Remove degree-2 vertices
    new_g, mapping = remove_degree_two_preserve_paths(g)
    
    print("\nReduced graph:")
    print("Vertices:", new_g.vcount())
    print("Edges:", new_g.get_edgelist())
    print("Weights:", new_g.es['weight'])
    print("Mapping to original vertices:", mapping)
    
    return g, new_g, mapping

if __name__ == "__main__":
    orig_g, reduced_g, mapping = test_with_example()