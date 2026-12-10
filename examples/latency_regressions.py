"""Flag endpoints whose observed latency is at least 50% above baseline."""

import piko as pk

frame = pk.DataFrame(
    {
        'endpoint': ['/search', '/items', '/new'],
        'baseline_ms': [100, 200, 0],
        'observed_ms': [160, 210, 80],
    }
)

result = (
    frame.filter(pk.col('baseline_ms').gt(0))
    .with_columns(
        (pk.col('observed_ms') / pk.col('baseline_ms')).alias('latency_ratio')
    )
    .filter(pk.col('latency_ratio').ge(1.5))
    .sort('latency_ratio', descending=True)
    .select('endpoint', 'latency_ratio')
    .rows()
)

print(result)
