"""Agent-facing planning, execution, diagnostics and evidence queries."""

from canvas.convergence.guide import diagnose_run, scan_plan
from canvas.database.campaign import campaign_report, research_report
from canvas.validation.campaign import verify_campaign
from canvas.validation.dynamics import cross_verify
from canvas.workflow.campaign import run_campaign


TOOLS = {func.__name__: func for func in (
    scan_plan, diagnose_run, run_campaign, campaign_report, research_report,
    cross_verify, verify_campaign,
)}
