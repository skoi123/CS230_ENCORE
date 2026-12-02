"""Check the benchmark's spend, data-access and input boundaries."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sm_bundle', ROOT/'scripts/aws/build_sagemaker_bundle.py')
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class SageMakerBenchmarkTests(unittest.TestCase):
    def test_job_is_bounded_without_persistent_compute(self):
        _, _, job = bundle.documents()
        self.assertEqual(job['ResourceConfig']['InstanceCount'], 1)
        self.assertLessEqual(job['StoppingCondition']['MaxRuntimeInSeconds'], 3600)
        self.assertNotIn('KeepAlivePeriodInSeconds', job['ResourceConfig'])
        self.assertFalse(job['EnableManagedSpotTraining'])
        self.assertTrue(job['EnableInterContainerTrafficEncryption'])
        self.assertNotIn('VpcConfig', job)

    def test_role_cannot_read_unrelated_data_or_modify_iam(self):
        trust, policy, _ = bundle.documents()
        self.assertEqual(trust['Statement'][0]['Principal'], {'Service': 'sagemaker.amazonaws.com'})
        self.assertEqual(trust['Statement'][0]['Condition']['StringEquals']['aws:SourceAccount'], bundle.ACCOUNT)
        for statement in policy['Statement']:
            actions = statement['Action']
            if isinstance(actions, str): actions = [actions]
            for action in actions:
                self.assertNotIn('*', action)
                self.assertNotIn(action.split(':')[0], ['iam', 'sts', 'ec2', 'sagemaker'])
            if statement['Resource'] == '*':
                self.assertEqual(actions, ['ecr:GetAuthorizationToken'])
            if 's3:GetObject' in actions:
                self.assertEqual(statement['Resource'], f'arn:aws:s3:::{bundle.BUCKET}/encore-benchmark/inputs/*')
            if 's3:PutObject' in actions:
                self.assertEqual(statement['Resource'], f'arn:aws:s3:::{bundle.BUCKET}/encore-benchmark/outputs/*')


if __name__ == '__main__': unittest.main()
