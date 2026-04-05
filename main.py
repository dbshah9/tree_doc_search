from pyspark.sql import SparkSession
from rag import rag_query

CONTRACT = """
# Employment Contract

## Section 1: Parties
This agreement is between Acme Corp and the Employee named herein.

## Section 2: Compensation
Base salary is $120,000 per year, paid bi-weekly.

### Section 2.1: Bonuses
Performance bonuses are awarded annually based on KPIs agreed in Q1.

## Section 3: Termination

### Section 3.1: Termination by Employee
Employee must provide 30 days written notice before resignation.

### Section 3.2: Termination by Employer
Employer may terminate with cause immediately, or without cause
with 60 days written notice and a severance equal to one month salary.

## Section 4: Confidentiality
Employee agrees not to disclose proprietary information for 2 years
after termination of this agreement.
"""

MANUAL = """
# Product Manual: Widget X200

## Chapter 1: Installation
Unbox the unit and place it on a flat surface.
Connect the power cable to a grounded outlet.

## Chapter 2: Operation
Press the green button to start. The LED will turn blue when ready.

### Chapter 2.1: Error Codes
- E01: Power fault. Check cable connection.
- E02: Overheating. Allow 30 minutes to cool.
- E03: Sensor failure. Contact support.

## Chapter 3: Maintenance
Clean the exterior monthly with a dry cloth.
Replace filter every 6 months.
"""

if __name__ == "__main__":
    spark = (
        SparkSession.builder
        .appName("VectorlessRAG")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    API_KEY = "YOUR_ANTHROPIC_API_KEY"

    queries = [
        "How much notice does the employer need to give when terminating?",
        "What does error code E02 mean?",
        "When are bonuses paid?",
    ]

    for q in queries:
        print(f"\nQ: {q}")
        answer = rag_query(
            documents=[CONTRACT, MANUAL],
            query=q,
            api_key=API_KEY,
            spark=spark,
        )
        print(f"A: {answer}")