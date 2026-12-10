"""Find workflows where failed attempts consumed the most time."""

import piko as pk

frame = pk.DataFrame(
    {
        'workflow': ['extract', 'sync', 'extract', 'extract'],
        'status': ['failed', 'failed', 'failed', 'ok'],
        'duration_s': [40, 35, 20, 90],
    }
)

result = (
    frame.filter(pk.col('status').eq('failed'))
    .group_by('workflow')
    .agg(failed_seconds=pk.col('duration_s').sum())
    .sort('failed_seconds', descending=True)
    .rows()
)

print(result)
