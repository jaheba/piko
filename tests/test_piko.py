import os
import unittest
from contextlib import ExitStack
from pathlib import Path


class FrameCases:
    def test_agent_workflows(self):
        examples = Path(__file__).resolve().parents[1] / 'examples'
        expected = {
            'invoice_reconciliation': [
                {'invoice': 'B', 'delta_cents': 250},
                {'invoice': 'C', 'delta_cents': -100},
            ],
            'ticket_triage': [
                {'ticket': 'T5', 'severity': 4, 'age_hours': 36},
                {'ticket': 'T2', 'severity': 4, 'age_hours': 30},
                {'ticket': 'T1', 'severity': 2, 'age_hours': 48},
            ],
            'tool_costs': [
                {
                    'tool': 'search',
                    'cost_cents': 15,
                    'calls': 5,
                    'cents_per_call': 3.0,
                },
                {
                    'tool': 'extract',
                    'cost_cents': 4,
                    'calls': 1,
                    'cents_per_call': 4.0,
                },
            ],
            'model_evals': [
                {'model': 'large', 'mean_score': 1.0},
                {'model': 'small', 'mean_score': 0.75},
            ],
            'latency_regressions': [{'endpoint': '/search', 'latency_ratio': 1.6}],
            'stock_reorders': [{'sku': 'cable', 'reorder_units': 7}],
            'missing_evidence': [
                {'claim': 'B', 'source_url': None, 'quote': 'Excerpt B'},
                {
                    'claim': 'C',
                    'source_url': 'https://example.test/c',
                    'quote': None,
                },
            ],
            'failed_runs': [
                {'workflow': 'extract', 'failed_seconds': 60},
                {'workflow': 'sync', 'failed_seconds': 35},
            ],
            'normalized_expenses': [
                {'category': 'compute', 'total_usd': 110.0},
                {'category': 'storage', 'total_usd': 10.0},
            ],
            'search_evidence': [
                {'document': 'doc-a', 'score': 0.875},
                {'document': 'doc-b', 'score': 0.8125},
            ],
        }

        for name, rows in expected.items():
            with self.subTest(example=name):
                source = (examples / f'{name}.py').read_text()
                self.assertEqual(self.run_code(source, 'result'), rows)

    def test_select_and_filter(self):
        actual = self.run_code(
            """
scores = [10, None, 5]
df = pk.DataFrame({'name': ['Ada', 'Lin', 'Sam'], 'score': scores})
scores[0] = 0
result = df.filter(pk.col('score').ge(5) & ~pk.col('score').is_null()).select(
    'name', (pk.col('score') / 10).alias('normalized')
)
""",
            '(result.rows(), result.schema(), df.head(1).rows())',
        )
        self.assertEqual(
            actual,
            (
                [
                    {'name': 'Ada', 'normalized': 1.0},
                    {'name': 'Sam', 'normalized': 0.5},
                ],
                {'name': 'String', 'normalized': 'Float64'},
                [{'name': 'Ada', 'score': 10}],
            ),
        )

    def test_with_columns_and_empty_schema(self):
        actual = self.run_code(
            """
df = pk.DataFrame({'a': (1, 2), 'b': [2, 4]})
result = df.with_columns((pk.col('a') + 1).alias('a'), (pk.col('a') * pk.col('b')).alias('c'))
empty = result.head(0).select('a', 'c')
""",
            '(result.rows(), empty.rows(), empty.schema())',
        )
        self.assertEqual(
            actual,
            (
                [{'a': 2, 'b': 2, 'c': 2}, {'a': 3, 'b': 4, 'c': 8}],
                [],
                {'a': 'Int64', 'c': 'Int64'},
            ),
        )

    def test_comparisons_and_null_logic(self):
        actual = self.run_code(
            """
df = pk.DataFrame({'n': [1, 2, None], 'b': [False, True, None]})
result = df.select(
    pk.col('n').lt(2).alias('lt'),
    pk.col('n').le(2).alias('le'),
    pk.col('n').gt(1).alias('gt'),
    pk.col('n').ne(1).alias('ne'),
    pk.col('n').eq(1).alias('eq'),
    (pk.col('b') & None).alias('and'),
    (pk.col('b') | None).alias('or'),
    pk.col('b').is_null().alias('null')
)
""",
            'result.rows()',
        )
        self.assertEqual(
            actual,
            [
                {
                    'lt': True,
                    'le': True,
                    'gt': False,
                    'ne': False,
                    'eq': True,
                    'and': False,
                    'or': None,
                    'null': False,
                },
                {
                    'lt': False,
                    'le': True,
                    'gt': True,
                    'ne': True,
                    'eq': False,
                    'and': None,
                    'or': True,
                    'null': False,
                },
                {
                    'lt': None,
                    'le': None,
                    'gt': None,
                    'ne': None,
                    'eq': None,
                    'and': None,
                    'or': None,
                    'null': True,
                },
            ],
        )

    def test_group_by(self):
        actual = self.run_code(
            """
df = pk.DataFrame({'country': ['GB', 'DE', 'GB', None], 'amount': [4, 9, 6, None]})
g = df.group_by('country').agg(
    revenue=pk.col('amount').sum(),
    average=pk.col('amount').mean(),
    adjusted=pk.col('amount').sum() - 1
)
empty = df.head(0).group_by('country').agg(revenue=pk.col('amount').sum())
""",
            '(g.rows(), empty.rows(), empty.schema())',
        )
        self.assertEqual(
            actual,
            (
                [
                    {'country': 'GB', 'revenue': 10, 'average': 5.0, 'adjusted': 9},
                    {'country': 'DE', 'revenue': 9, 'average': 9.0, 'adjusted': 8},
                    {'country': None, 'revenue': 0, 'average': None, 'adjusted': -1},
                ],
                [],
                {'country': 'String', 'revenue': 'Int64'},
            ),
        )

    def test_sort_stability_and_exact_names(self):
        actual = self.run_code(
            """
df = pk.DataFrame({'*': [None, 1, 1, 2, 2], '^x$': ['a', 'b', 'c', 'd', 'e'], 'second': [0, 1, 1, 0, 1]})
""",
            "df.sort('*', 'second', descending=True).select('^x$', '*').rows()",
        )
        self.assertEqual(
            actual,
            [
                {'^x$': 'e', '*': 2},
                {'^x$': 'd', '*': 2},
                {'^x$': 'b', '*': 1},
                {'^x$': 'c', '*': 1},
                {'^x$': 'a', '*': None},
            ],
        )

    def test_exports_all_rows(self):
        actual = self.run_code(
            "df = pk.DataFrame({'a': list(range(150))})",
            '(df.rows(), df.to_dicts())',
        )
        rows = [{'a': i} for i in range(150)]
        self.assertEqual(actual, (rows, rows))

    def test_validation(self):
        for expression, error, message in (
            ("pk.DataFrame({'a': [1], 'b': []})", 'ValueError', 'same length'),
            ("pk.DataFrame({'a': [1, 'x']})", 'ValueError', 'mixed types'),
            ("df.select('missing')", 'ValueError', 'unknown column'),
            (
                "df.filter(pk.col('a') == 1)",
                'TypeError',
                'filter expects a Piko expression',
            ),
            ("df.filter(pk.col('a'))", 'TypeError', 'Boolean expression'),
            (
                "df.group_by('a').agg(values=pk.col('a'))",
                'ValueError',
                'needs sum() or mean()',
            ),
            ("df.select('a', pk.col('a'))", 'ValueError', 'duplicate output'),
            ("df.select(pk.col('a') + 'x')", 'TypeError', 'cannot apply add'),
            ("df.select(pk.col('a') + (2**63 - 1))", 'OverflowError', 'signed 64 bits'),
            ("pk.DataFrame({'a': range(10)})", 'TypeError', 'must be a list or tuple'),
        ):
            with self.subTest(expression=expression):
                actual = self.run_code(
                    f"df = pk.DataFrame({{'a': [1]}})\nmessage = ''\ntry:\n    {expression}\n"
                    f'except {error} as exc:\n    message = str(exc)\n',
                    'message',
                )
                self.assertIn(message, actual)


class CPythonTests(FrameCases, unittest.TestCase):
    def run_code(self, source, result):
        import piko

        namespace = {'pk': piko}
        exec(source, namespace)  # noqa: S102 (shared test fixtures)
        return eval(result, namespace)


@unittest.skipUnless(os.environ.get('PIKO_TEST_MONTY') == '1', 'set PIKO_TEST_MONTY=1')
class MontyTests(FrameCases, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pydantic_monty import Monty, MountDir

        source = Path(__file__).resolve().parents[1] / 'src'
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.mount = stack.enter_context(
            MountDir(host_path=source, mode='read-only', virtual_path='/data')
        )
        cls.pool = stack.enter_context(
            Monty(binary_path=os.environ.get('PIKO_MONTY_BINARY'))
        )

    def run_code(self, source, result):
        with self.pool.checkout() as session:
            return session.feed_run(
                'import piko as pk\n' + source + '\n' + result, mount=self.mount
            )
