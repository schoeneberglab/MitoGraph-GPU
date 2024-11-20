import igraph as ig

def create_junction_graph_with_heap(original_graph, N, node_gap=2):
    # Step 1: Create a min-heap of the first N vertices based on their degree
    # junctions = [(original_graph.degree(v), v) for v in range(N)]
    junctions = [(original_graph.degree(v.index), v.index) for v in original_graph.vs if v["junction"]]
    N = len(junctions)
    frame_segment_nodes = []
    
    # Step 2: Create a new graph with N vertices (the junctions)
    classic_graph = ig.Graph(directed=False)
    classic_graph.add_vertices(N)

    # --------------------------------------------------------------------
    # We can uncomment this to get all met data about vertices
    # classic_graph.vs["coordinate"] = original_graph.vs["coordinate"][:N]
    # classic_graph.vs["index"] = original_graph.vs["index"][:N]
    # classic_graph.vs["intensity"] = original_graph.vs["intensity"][:N]
    # classic_graph.vs["width"] = original_graph.vs["width"][:N]
    # ---------------------------------------------------------------------

    # added_edges = set()  # To track added edges and avoid duplicates
    visited = set()  # To track visited vertices for DFS
    current_junc_index = 0
    
    # Step 3: Process vertices in the heap
    while current_junc_index < len(junctions):
        deg, vertex = junctions[current_junc_index] # Get the vertex and explore all edges from this junction first
        if deg <= 0:
            current_junc_index += 1
            continue 
        else:
            junctions[current_junc_index] = (deg - 1, vertex)
        
        stack = [(vertex, 0)]  # Stack for DFS with (current_vertex, accumulated_distance, sequence_no)
        # We will not add junctions in visited. Junctions addition will depend on degree of the junction
        segment_nodes = [vertex]
        seq_no = 1
        prev_vertex = -1
        while stack:
            # print("Stack Running : ", stack)
            current_vertex, current_distance = stack.pop()
            neighbor = None
            # Iterate over neighbors
            for n_vertex in original_graph.neighbors(current_vertex):
                # If the neighbor is already visited, skip it
                if n_vertex != current_vertex and n_vertex not in visited and prev_vertex != n_vertex:
                    neighbor = n_vertex
                    break

            if neighbor == None:
                print("This could be a noisy loop....Removing it. Not adding it to frame segments and classical graph")
                break
            # Accumulate distance (assuming edge weights are stored in 'weight' attribute)
            edge_weight = original_graph.es[original_graph.get_eid(current_vertex, neighbor)]['distance']
            total_distance = current_distance + edge_weight
            
            
            # If the neighbor is a junction and a new edge, add to the new graph
            if neighbor < N:
                # edge = tuple((vertex, neighbor))  # Use sorted tuple to avoid duplicates
                # if edge not in added_edges:
                classic_graph.add_edge(vertex, neighbor, distance=total_distance)
                # added_edges.add(edge)
                junctions[neighbor] = (junctions[neighbor][0] - 1, neighbor)
                segment_nodes.append(neighbor)
                frame_segment_nodes.append(segment_nodes)
                break
            else:
                # Mark the neighbor as visited
                visited.add(neighbor)
                prev_vertex = current_vertex
                # Otherwise, continue the traversal
                if seq_no % (1 + node_gap) == 0:
                    segment_nodes.append(neighbor)
                seq_no += 1
                stack.append((neighbor, total_distance))
    
    return classic_graph, frame_segment_nodes

if __name__ == '__main__':
    # Example usage
    original_graph = ig.Graph(edges=[(0, 5), (5, 24), (24, 25), (25, 1),
                                    (0, 6), (6, 4), (4, 7), (7, 2),
                                    (4, 8), (8, 9), (9, 10), (10, 2),
                                    (0,11), (11, 12), (12, 13), (13, 3),
                                    (0, 14), (14, 15), (15, 16), (16, 17), (17, 18), (18, 19), (19, 0),
                                    (2, 20), (20, 21), (21, 22), (22, 23), (23, 2)], directed=False)
    original_graph.es['distance'] = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3]  # Example weights
    N = len(original_graph.vs)
    M = 5
    original_graph.vs["junction"] = [True] * M + [False] * (N - M)
    classic_graph, segment_nodes = create_junction_graph_with_heap(original_graph, 5)
    print(classic_graph)
    print(classic_graph.es['distance'])
    print(segment_nodes)