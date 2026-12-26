# Cache invalidation

A stale catalog entry can survive a price change if a reader repopulates the cache between the database update and the eviction. Attach a version to each cached record and discard writes from older versions.

For frequently requested objects, a single worker should refresh an expired entry while other readers use the previous value briefly. This prevents a burst of simultaneous requests from overwhelming the database.

Track hit rate, age of cached values, and the number of refresh failures separately. A high hit rate can hide old data when invalidation events are delayed.
