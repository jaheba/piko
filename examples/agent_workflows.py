"""Ten analyses over small tables returned by agent tools."""

import piko as pk


def reconcile_invoices(columns):
    """Find invoice discrepancies to review before approving a batch."""
    return (
        pk.DataFrame(columns)
        .with_columns(
            (pk.col('charged_cents') - pk.col('expected_cents')).alias('delta_cents')
        )
        .filter(pk.col('delta_cents').ne(0))
        .sort('delta_cents', descending=True)
        .select('invoice', 'delta_cents')
        .rows()
    )


def triage_tickets(columns):
    """Choose the most severe open tickets that have waited a day."""
    return (
        pk.DataFrame(columns)
        .filter(pk.col('status').eq('open') & pk.col('age_hours').ge(24))
        .sort('severity', 'age_hours', descending=True)
        .head(3)
        .select('ticket', 'severity', 'age_hours')
        .rows()
    )


def summarize_tool_cost(columns):
    """Identify expensive tools by total cost and cost per call."""
    return (
        pk.DataFrame(columns)
        .group_by('tool')
        .agg(cost_cents=pk.col('cost_cents').sum(), calls=pk.col('calls').sum())
        .filter(pk.col('calls').gt(0))
        .with_columns((pk.col('cost_cents') / pk.col('calls')).alias('cents_per_call'))
        .sort('cost_cents', descending=True)
        .rows()
    )


def compare_model_evals(columns):
    """Rank candidate models by mean score on the same evaluation cases."""
    return (
        pk.DataFrame(columns)
        .group_by('model')
        .agg(mean_score=pk.col('score').mean())
        .sort('mean_score', descending=True)
        .rows()
    )


def flag_latency_regressions(columns):
    """Flag endpoints whose observed latency is at least 50% above baseline."""
    return (
        pk.DataFrame(columns)
        .filter(pk.col('baseline_ms').gt(0))
        .with_columns(
            (pk.col('observed_ms') / pk.col('baseline_ms')).alias('latency_ratio')
        )
        .filter(pk.col('latency_ratio').ge(1.5))
        .sort('latency_ratio', descending=True)
        .select('endpoint', 'latency_ratio')
        .rows()
    )


def plan_stock_reorders(columns):
    """Draft reorder quantities when unreserved stock falls below minimum."""
    return (
        pk.DataFrame(columns)
        .with_columns((pk.col('on_hand') - pk.col('reserved')).alias('available'))
        .filter(pk.col('available').lt(pk.col('minimum')))
        .select('sku', (pk.col('target') - pk.col('available')).alias('reorder_units'))
        .sort('reorder_units', descending=True)
        .rows()
    )


def find_missing_evidence(columns):
    """Find extracted claims that need a source or a supporting quote."""
    return (
        pk.DataFrame(columns)
        .filter(pk.col('source_url').is_null() | pk.col('quote').is_null())
        .select('claim', 'source_url', 'quote')
        .rows()
    )


def summarize_failed_runs(columns):
    """Find workflows where failed attempts consumed the most time."""
    return (
        pk.DataFrame(columns)
        .filter(pk.col('status').eq('failed'))
        .group_by('workflow')
        .agg(failed_seconds=pk.col('duration_s').sum())
        .sort('failed_seconds', descending=True)
        .rows()
    )


def normalize_expenses(columns):
    """Convert expense amounts using supplied rates and total them by category."""
    return (
        pk.DataFrame(columns)
        .with_columns((pk.col('amount') * pk.col('usd_per_unit')).alias('usd'))
        .group_by('category')
        .agg(total_usd=pk.col('usd').sum())
        .sort('total_usd', descending=True)
        .rows()
    )


def select_search_evidence(columns):
    """Select two documents for the next step from relevance and freshness scores."""
    return (
        pk.DataFrame(columns)
        .select(
            'document',
            (pk.col('relevance') * 0.75 + pk.col('freshness') * 0.25).alias('score'),
        )
        .sort('score', descending=True)
        .head(2)
        .rows()
    )


def run_examples():
    """Run each analysis on a sample tool response."""
    return {
        'invoice_reconciliation': reconcile_invoices(
            {
                'invoice': ['A', 'B', 'C'],
                'expected_cents': [1200, 1000, 900],
                'charged_cents': [1200, 1250, 800],
            }
        ),
        'ticket_triage': triage_tickets(
            {
                'ticket': ['T1', 'T2', 'T3', 'T4', 'T5'],
                'status': ['open', 'open', 'closed', 'open', 'open'],
                'severity': [2, 4, 5, 5, 4],
                'age_hours': [48, 30, 60, 2, 36],
            }
        ),
        'tool_costs': summarize_tool_cost(
            {
                'tool': ['search', 'extract', 'search', 'summarize'],
                'cost_cents': [10, 4, 5, 0],
                'calls': [2, 1, 3, 0],
            }
        ),
        'model_evals': compare_model_evals(
            {
                'model': ['small', 'large', 'small', 'large'],
                'score': [0.5, 1.0, 1.0, 1.0],
            }
        ),
        'latency_regressions': flag_latency_regressions(
            {
                'endpoint': ['/search', '/items', '/new'],
                'baseline_ms': [100, 200, 0],
                'observed_ms': [160, 210, 80],
            }
        ),
        'stock_reorders': plan_stock_reorders(
            {
                'sku': ['cable', 'adapter', 'charger'],
                'on_hand': [12, 3, 6],
                'reserved': [9, 0, 1],
                'minimum': [4, 2, 5],
                'target': [10, 7, 8],
            }
        ),
        'missing_evidence': find_missing_evidence(
            {
                'claim': ['A', 'B', 'C'],
                'source_url': [
                    'https://example.test/a',
                    None,
                    'https://example.test/c',
                ],
                'quote': ['Excerpt A', 'Excerpt B', None],
            }
        ),
        'failed_runs': summarize_failed_runs(
            {
                'workflow': ['extract', 'sync', 'extract', 'extract'],
                'status': ['failed', 'failed', 'failed', 'ok'],
                'duration_s': [40, 35, 20, 90],
            }
        ),
        'normalized_expenses': normalize_expenses(
            {
                'category': ['compute', 'storage', 'compute'],
                'amount': [60.0, 20.0, 40.0],
                'usd_per_unit': [1.0, 0.5, 1.25],
            }
        ),
        'search_evidence': select_search_evidence(
            {
                'document': ['doc-a', 'doc-b', 'doc-c'],
                'relevance': [1.0, 0.75, 0.5],
                'freshness': [0.5, 1.0, 0.5],
            }
        ),
    }
