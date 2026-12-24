# SPDX-License-Identifier: Apache-2.0
#
# Mars HTHPCC cugraph subset — graph properties (mirrors upstream
# pylibcugraph/graph_properties.pyx contract; pure data, no native state).


class GraphProperties:
    """
    Properties defining the intended semantics of a graph.

    Parameters
    ----------
    is_symmetric : bool (default False)
        Whether the graph is symmetric (undirected semantics). Traversal and
        component algorithms treat a symmetric graph as having edges in both
        directions.
    is_multigraph : bool (default False)
        Whether the graph is a multigraph. Unsupported in the Mars subset
        (must be False).
    """

    def __init__(self, is_symmetric=False, is_multigraph=False):
        if is_multigraph:
            raise NotImplementedError(
                "is_multigraph=True is unsupported in the Mars HTHPCC "
                "cugraph subset (single-partition, simple-graph semantics).")
        self.is_symmetric = bool(is_symmetric)
        self.is_multigraph = bool(is_multigraph)

    def __repr__(self):
        return (f"GraphProperties(is_symmetric={self.is_symmetric}, "
                f"is_multigraph={self.is_multigraph})")

    def __eq__(self, other):
        if not isinstance(other, GraphProperties):
            return NotImplemented
        return (self.is_symmetric == other.is_symmetric and
                self.is_multigraph == other.is_multigraph)