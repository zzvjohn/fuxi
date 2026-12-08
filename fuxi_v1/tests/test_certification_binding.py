"""RC-01/RC-02: certificate -> audit['data_certification'] binding.

The binding is the audit-channel projection of the derived certificate, with the
same row-form contract as ``historical_adapter`` (payload['audit']
['data_certification']).  RC-02 keeps the layers apart: the certificate records
verifiability of the *declared research scope*, while snapshot.quality stays the
independent investment-grade assurance layer and must never be rewritten here.
"""
import json
from pathlib import Path
import unittest

from fuxi_v1.certification_columnar import certify_columnar
from fuxi_v1.full_market_input import certification_binding
from fuxi_v1.reachability import audit_reachability
from fuxi_v1.tests.test_columnar_certification import _declaration, _fixture_payload, _life
from fuxi_v1.tests.test_kernel import scratch_directory


ROOT = Path(__file__).resolve().parents[2]
BINDING_KEYS = {'certification_hash', 'flags', 'blocking_gaps', 'residual_gaps', 'claim_scope'}
# The independent assurance layer that RC-02 deliberately keeps as three False
# flags plus declared gaps; the binding must never feed back into it.
QUALITY = {'pit_certified': False, 'universe_certified': False, 'account_events_certified': False,
           'gaps': ['historical_revision_archive_unverified',
                    'name_announcement_times_daily_proxy',
                    'corporate_actions_vendor_terms_not_holder_settlement_receipts',
                    'tiny_adjustment_drift_declared_research_sensitivity',
                    'incomplete_event_and_retired_asset_marks']}


def _fixture_certificate(directory):
    payload = _fixture_payload(directory)
    certificate = certify_columnar(payload, declaration=_declaration(fields=['close', 'turnover_rate']),
                                   lifecycle=_life())
    return payload, certificate


def _assert_independent_quality(testcase, quality):
    """RC-02: quality stays three False flags plus the declared gap list."""
    for name in ('pit_certified', 'universe_certified', 'account_events_certified'):
        testcase.assertIs(quality.get(name), False, name)
    testcase.assertEqual(quality.get('gaps'), QUALITY['gaps'])


def _live_snapshot_dir():
    base = ROOT / 'data' / 'fuxi_unified' / 'snapshots'
    if not base.is_dir():
        return None
    candidates = [path for path in base.glob('fullmarket_columnar_*') if (path / 'input.json').is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path / 'input.json').stat().st_mtime)


class CertificationBindingTests(unittest.TestCase):
    def setUp(self):
        self.scratch = scratch_directory()
        self.path = self.scratch.__enter__()

    def tearDown(self):
        self.scratch.__exit__(None, None, None)

    def test_binding_dict_mirrors_row_form_contract(self):
        _, certificate = _fixture_certificate(self.path)
        binding = certification_binding(certificate)
        self.assertEqual(set(binding), BINDING_KEYS)
        self.assertEqual(binding['certification_hash'], certificate['certification_hash'])
        self.assertEqual(binding['flags'],
                         {name: flag['value'] for name, flag in certificate['flags'].items()})
        self.assertEqual(binding['blocking_gaps'], certificate['blocking_gaps'])
        self.assertEqual(binding['residual_gaps'], certificate['residual_gaps'])
        self.assertEqual(binding['claim_scope'], certificate['claim_scope'])
        # flags project the boolean value, not the row-form flag object.
        self.assertTrue(all(isinstance(value, bool) for value in binding['flags'].values()))
        self.assertEqual(json.loads(json.dumps(binding, sort_keys=True, separators=(',', ':'),
                                               allow_nan=False)), binding)

    def test_binding_never_rewrites_snapshot_quality(self):
        _, certificate = _fixture_certificate(self.path)
        before = json.loads(json.dumps(QUALITY))
        snapshot = {'quality': dict(QUALITY)}
        audit = {}
        payload = {'snapshot': snapshot, 'audit': audit}
        audit['data_certification'] = certification_binding(certificate)
        # payload['audit'] is the same object saved to AUDIT.json.
        self.assertIs(payload['audit'], audit)
        self.assertEqual(snapshot['quality'], before)
        _assert_independent_quality(self, snapshot['quality'])
        self.assertNotIn('quality', audit['data_certification'])
        self.assertFalse(set(audit['data_certification']) & set(QUALITY))

    def test_reachability_reports_bound_certification_hash(self):
        payload, certificate = _fixture_certificate(self.path)
        binding = certification_binding(certificate)
        sessions = payload['snapshot']['sessions']
        reachability_payload = {
            'snapshot': {'sessions': sessions, 'quality': dict(QUALITY)},
            'market': {'bars': [], 'event_coverage_certified': True, 'tradability_certified': True},
            'audit': {'data_certification': binding},
        }
        policy = {'request': {'research_start': sessions[0], 'research_end': sessions[-1],
                              'bootstrap_replicates': 100, 'alpha': 0.05, 'max_trials': 10},
                  'minimum_effective_sections': 10, 'policy_hash': 'p' * 64}
        report = audit_reachability(reachability_payload, policy)
        self.assertEqual(report['certification_hash'], certificate['certification_hash'])
        self.assertIsNotNone(report['certification_hash'])
        self.assertEqual(report['certified_claims'], binding['flags'])
        self.assertEqual(report['certification_gaps'], certificate['blocking_gaps'])

    def test_live_snapshot_without_binding_documents_rc01_defect(self):
        # RC-01 evidence: a frozen snapshot built before this change carries no
        # audit binding, so reachability still reports a null certification_hash.
        # After the Lead's rebuild the binding exists and this test skips.
        directory = _live_snapshot_dir()
        if directory is None:
            self.skipTest('no frozen fullmarket_columnar snapshot in this checkout')
        with (directory / 'input.json').open('rb') as stream:
            live = json.load(stream)
        audit = live.get('audit') or {}
        if 'data_certification' in audit:
            self.skipTest('snapshot already rebuilt with the RC-01 binding')
        self.assertNotIn('data_certification', audit)
        # The exact read performed by reachability.audit_reachability.
        self.assertIsNone((audit.get('data_certification') or {}).get('certification_hash'))
        _assert_independent_quality(self, live['snapshot']['quality'])

    def test_live_snapshot_binding_consistent_when_present(self):
        # Read-only check of the rebuilt artifact: the binding must be exactly the
        # audit projection of the embedded certificate, on disk and in AUDIT.json.
        directory = _live_snapshot_dir()
        if directory is None:
            self.skipTest('no frozen fullmarket_columnar snapshot in this checkout')
        with (directory / 'input.json').open('rb') as stream:
            live = json.load(stream)
        binding = (live.get('audit') or {}).get('data_certification')
        if binding is None:
            self.skipTest('frozen snapshot predates RC-01 binding; rebuild verifies the projection')
        self.assertEqual(binding, certification_binding(live['certificate']))
        self.assertIsNotNone(binding['certification_hash'])
        _assert_independent_quality(self, live['snapshot']['quality'])
        with (directory / 'AUDIT.json').open('rb') as stream:
            on_disk_audit = json.load(stream)
        self.assertEqual(on_disk_audit['data_certification'], binding)


if __name__ == '__main__':
    unittest.main()
