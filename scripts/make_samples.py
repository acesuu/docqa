"""Create sample documents for a fictional company, "Northwind Remote".

We write our own documents so we KNOW every fact in them. That makes it easy
to check later whether the system finds the right answer (Phase 7 evaluation).

    python -m uv run python scripts/make_samples.py
"""

from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).resolve().parents[1] / "data" / "samples"

HANDBOOK_PAGES = {
    "1. Welcome and Working Hours": """
Welcome to Northwind Remote. We are a fully remote software company with employees in 14 countries.
Our clients are mostly in the United States, so our core working hours follow US Eastern Time.

All engineers must be available from 10:00 to 15:00 US Eastern Time, Monday to Friday. These five hours are called core hours. Outside core hours you may organise your own schedule, as long as you work 40 hours per week in total.

Daily stand-up meetings take place at 10:15 US Eastern Time and last no longer than 15 minutes. If you cannot attend, post a written update in the #standup channel before 10:15.
""",
    "2. Equipment and Internet": """
Every new employee receives a company laptop within 5 working days of their start date. You may choose between a 14-inch MacBook Pro and a Lenovo ThinkPad X1 Carbon.

Company laptops remain the property of Northwind Remote. When you leave the company, the laptop and charger must be shipped back within 10 calendar days of your last working day. Northwind pays for the return shipping. If equipment is not returned, its current value is deducted from your final salary payment.

Internet costs are reimbursed up to 40 US dollars per month. Submit your monthly internet bill through the Expenses app before the 5th day of the following month. A backup mobile data plan is reimbursed up to 15 US dollars per month for engineers who are on call.
""",
    "3. Leave and Holidays": """
Full-time employees receive 22 days of paid annual leave per calendar year, in addition to the public holidays of their country of residence. Leave requests of more than 3 consecutive days must be submitted at least 14 days in advance.

Up to 5 unused leave days may be carried over to the next year. Carried-over days expire on 31 March. Any other unused leave days are lost at the end of the year and are not paid out.

Sick leave is unlimited but must be reported to your manager before 10:00 US Eastern Time on the day of absence. For absences longer than 3 days, a doctor's note is required.

Parents receive 16 weeks of fully paid parental leave, which can be taken any time within the first year after the birth or adoption of a child.
""",
    "4. Security and Conduct": """
Two-factor authentication is mandatory for all company accounts, including email, GitHub, and cloud consoles. Hardware security keys are provided on request.

Never store customer data on personal devices. Customer production databases may only be accessed through the company VPN, and access is logged.

Report any suspected security incident to security@northwind.example within 1 hour of noticing it, even if you are not sure it is a real incident. You will never be punished for reporting a false alarm.

Passwords must be at least 14 characters long and stored in the company password manager. Sharing passwords over chat or email is not allowed.
""",
}

FAQ_MD = """# Northwind Remote - Engineering FAQ

## How do I get access to the production servers?
Request access in the #access-requests channel. Your manager must approve the request.
Production access is granted for 30 days and must then be renewed.

## Which programming languages do we use?
Our backend is written in Python (FastAPI) and our frontend in TypeScript (React).
Data pipelines use Python and SQL. New services must not be written in other languages
without approval from the architecture group.

## How are code reviews done?
Every pull request needs at least one approval from another engineer.
Pull requests that change database schemas need two approvals, including one from a senior engineer.
Reviewers should respond within one working day.

## What is the on-call policy?
Engineers join the on-call rotation after their first 3 months.
Each on-call shift lasts one week. On-call engineers receive an extra 150 US dollars per week
and must respond to critical alerts within 15 minutes.

## How do I learn new skills?
Every employee has a yearly learning budget of 1,000 US dollars for courses, books, and conferences.
Requests above 300 US dollars need manager approval.
"""

UPDATES_TXT = """Northwind Remote - Policy Updates (November 2026)

The internet reimbursement limit has been raised from 40 to 50 US dollars per month, starting 1 January 2027.

The company retreat in 2027 will take place in Lisbon, Portugal, from 14 to 18 June. Travel and hotel costs are covered by the company.

From 1 February 2027, all new repositories must include a README file and automated tests that run in CI.
"""


def make_pdf(path: Path) -> None:
    pdf = FPDF()
    pdf.set_margins(20, 20, 20)
    for title, body in HANDBOOK_PAGES.items():
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, title)
        pdf.ln(4)
        pdf.set_font("Helvetica", size=11)
        for para in body.strip().split("\n\n"):
            pdf.multi_cell(0, 6, para.strip())
            pdf.ln(3)
    pdf.output(str(path))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_pdf(OUT / "northwind_handbook.pdf")
    (OUT / "engineering_faq.md").write_text(FAQ_MD, encoding="utf-8")
    (OUT / "policy_updates_2026-11.txt").write_text(UPDATES_TXT, encoding="utf-8")
    print("Created:", *sorted(p.name for p in OUT.iterdir()), sep="\n  ")
