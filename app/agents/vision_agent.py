"""Conditional chart-analysis agent used when an FAA step creates a plot."""

from app.utils.model_output import generate_image_with_stage


class VisionAgent:
    def __init__(self, model_client=None, *, gemma_client=None):
        if model_client is not None and gemma_client is not None:
            raise ValueError("Pass model_client only; gemma_client is a legacy alias.")
        self.model_client = model_client if model_client is not None else gemma_client
        if self.model_client is None:
            raise ValueError("A model_client is required.")
        self.gemma = self.model_client

    def analyze(self, chart_path, case_context, investigative_lead):
        prompt = f"""
You are the Vision Agent supporting a financial fraud investigator.

Analyze the attached chart generated during this specific investigation step.
First identify the chart title and type, X-axis and Y-axis meanings, units,
time range, and any legend. Then describe only visible trends, clusters,
anomalies, outliers, and comparisons. Relate observations to the case and
selected investigative lead. Distinguish visible observations from hypotheses
and state what cannot be concluded from the chart. Do not infer customer
identity, intent, or fraud solely from a visual pattern. Do not invent values
that are not visible in the chart.

CASE CONTEXT:
{case_context}

INVESTIGATIVE LEAD:
{investigative_lead}

Return a concise chart interpretation that the Fraud Analyst Assistant can
integrate into its Analysis phase.
""".strip()
        return generate_image_with_stage(
            self.model_client,
            "Vision Agent",
            chart_path,
            prompt,
            max_new_tokens=700,
        )
