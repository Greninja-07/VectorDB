# Search architecture

An embedding maps a passage to a point in a high-dimensional space. Similar ideas tend to fall close together even when the vocabulary differs. This makes it possible to find a discussion of recovery using a question about restoring lost data.

The HNSW index connects each point to neighboring points in a layered graph. A query first follows long-range links, then explores more candidates at the bottom layer. Increasing the search breadth can recover more true neighbors at the cost of additional distance calculations.
