"""Read MERT-head status/logs from authenticated CloudShell; no mutations."""
import json
from pathlib import Path

import boto3


def main():
    region='us-west-2'; name='encore-mert-benchmark-heads-v1'
    receipt=boto3.client('sagemaker',region_name=region).describe_training_job(TrainingJobName=name)
    keys=['TrainingJobName','TrainingJobStatus','SecondaryStatus','FailureReason',
          'CreationTime','TrainingStartTime','TrainingEndTime','BillableTimeInSeconds']
    print(json.dumps({k:receipt[k] for k in keys if k in receipt},default=str),flush=True)
    client=boto3.client('logs',region_name=region)
    streams=client.describe_log_streams(logGroupName='/aws/sagemaker/TrainingJobs',
                                      logStreamNamePrefix=name+'/')['logStreams']
    for stream in streams:
        events=client.get_log_events(logGroupName='/aws/sagemaker/TrainingJobs',
             logStreamName=stream['logStreamName'],limit=16,startFromHead=False)['events']
        for event in events: print(event['message'],flush=True)
    (Path(__file__).resolve().parent/'latest_job_description.json').write_text(json.dumps(receipt,default=str))


if __name__=='__main__':main()
