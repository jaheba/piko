"""Rank candidate models by mean score on the same evaluation cases."""

import piko as pk

columns = {
    'model': ['small', 'large', 'small', 'large'],
    'score': [0.5, 1.0, 1.0, 1.0],
}

result = (
    pk.DataFrame(columns)
    .group_by('model')
    .agg(mean_score=pk.col('score').mean())
    .sort('mean_score', descending=True)
    .rows()
)

print(result)
