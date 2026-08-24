import os
from typing import Any, Dict, List, TypedDict

from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv
from pydantic import BaseModel

from openai import OpenAI
from langgraph.graph import StateGraph, START, END

import psycopg
import sqlglot
from sqlglot import exp


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")


if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY must be set in the .env file."
    )

if not DATABASE_URL:
    raise ValueError(
        "DATABASE_URL must be set in the .env file."
    )


# ============================================================
# GROQ CLIENT
# ============================================================

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="AI Database Analyst",
    description="Natural language interface for PostgreSQL databases",
    version="1.0.0"
)


# ============================================================
# REQUEST MODEL
# ============================================================

class QueryRequest(BaseModel):
    question: str


# ============================================================
# DATABASE CONNECTOR ABSTRACTION
# ============================================================

class DatabaseConnector:

    def test_connection(self):
        raise NotImplementedError

    def get_schema(self):
        raise NotImplementedError

    def get_relationships(self):
        raise NotImplementedError

    def execute_query(self, sql):
        raise NotImplementedError


# ============================================================
# POSTGRES CONNECTOR
# ============================================================

class PostgresConnector(DatabaseConnector):

    def __init__(self, database_url):
        self.database_url = database_url

    # --------------------------------------------------------
    # Test database connection
    # --------------------------------------------------------

    def test_connection(self):

        with psycopg.connect(
            self.database_url,
            connect_timeout=10
        ) as conn:

            return True

    # --------------------------------------------------------
    # Get database schema
    # --------------------------------------------------------

    def get_schema(self):

        query = """
            SELECT
                c.table_name,
                c.column_name,
                c.data_type,
                tc.constraint_type

            FROM information_schema.columns c

            LEFT JOIN information_schema.key_column_usage kcu
                ON c.table_schema = kcu.table_schema
                AND c.table_name = kcu.table_name
                AND c.column_name = kcu.column_name

            LEFT JOIN information_schema.table_constraints tc
                ON kcu.constraint_name = tc.constraint_name
                AND kcu.table_schema = tc.table_schema
                AND kcu.table_name = tc.table_name

            WHERE c.table_schema = 'public'

            ORDER BY
                c.table_name,
                c.ordinal_position;
        """

        with psycopg.connect(self.database_url) as conn:

            with conn.cursor() as cursor:

                cursor.execute(query)

                rows = cursor.fetchall()

                schema = {}

                for (
                    table_name,
                    column_name,
                    data_type,
                    constraint_type
                ) in rows:

                    if table_name not in schema:
                        schema[table_name] = []

                    schema[table_name].append({
                        "column": column_name,
                        "type": data_type,
                        "constraint": constraint_type
                    })

                return schema


    # --------------------------------------------------------
    # Get foreign-key relationships
    # --------------------------------------------------------

    def get_relationships(self):

        query = """
            SELECT
                tc.table_name AS source_table,
                kcu.column_name AS source_column,
                ccu.table_name AS target_table,
                ccu.column_name AS target_column

            FROM information_schema.table_constraints AS tc

            JOIN information_schema.key_column_usage AS kcu
                ON tc.constraint_name = kcu.constraint_name
                AND tc.table_schema = kcu.table_schema

            JOIN information_schema.constraint_column_usage AS ccu
                ON tc.constraint_name = ccu.constraint_name
                AND tc.table_schema = ccu.table_schema

            WHERE tc.constraint_type = 'FOREIGN KEY'
            AND tc.table_schema = 'public';
        """

        with psycopg.connect(self.database_url) as conn:

            with conn.cursor() as cursor:

                cursor.execute(query)

                rows = cursor.fetchall()

                relationships = []

                for (
                    source_table,
                    source_column,
                    target_table,
                    target_column
                ) in rows:

                    relationships.append({
                        "from": f"{source_table}.{source_column}",
                        "to": f"{target_table}.{target_column}"
                    })

                return relationships

    # --------------------------------------------------------
    # Execute SQL query
    # --------------------------------------------------------

    def execute_query(self, sql):

        with psycopg.connect(self.database_url) as conn:

            with conn.cursor() as cursor:

                cursor.execute(sql)

                # SELECT queries should always have
                # cursor.description available.
                if cursor.description is None:
                    return []

                columns = [
                    desc.name
                    for desc in cursor.description
                ]

                rows = cursor.fetchall()

                return [
                    dict(zip(columns, row))
                    for row in rows
                ]


# ============================================================
# CREATE POSTGRES CONNECTOR
# ============================================================

postgres = PostgresConnector(DATABASE_URL)


# ============================================================
# SQL VALIDATOR
# ============================================================

def validate_sql(sql: str):

    try:

        parsed = sqlglot.parse_one(
            sql,
            dialect="postgres"
        )

        # Only allow SELECT statements
        if not isinstance(parsed, exp.Select):

            return (
                False,
                "Only SELECT queries are allowed."
            )

        return True, None

    except Exception as e:

        return (
            False,
            f"Invalid SQL: {str(e)}"
        )


# ============================================================
# GENERATE SQL USING GROQ
# ============================================================

def generate_sql_from_context(
    question: str,
    schema: dict,
    relationships: list
):
    prompt = f"""
You are an SQL query generator.

Your job is to convert a user's natural language
question into a PostgreSQL SELECT query.

DATABASE SCHEMA:

{schema}

TABLE RELATIONSHIPS:

{relationships}

RULES:

1. Return ONLY the SQL query.
2. Only generate SELECT queries.
3. Never generate:
   - INSERT
   - UPDATE
   - DELETE
   - DROP
   - ALTER
   - TRUNCATE
4. Use ONLY tables that exist in the schema.
5. Use ONLY columns that exist in the schema.
6. Never invent a table or column.
7. Use the provided foreign-key relationships
   when joining tables.
8. Use PostgreSQL syntax.
9. If the requested information does not exist
   in the database schema, do not invent it.
10. Do not include markdown code fences.
11. Do not explain the SQL.

USER QUESTION:

{question}

Return the SQL query now.
"""

    try:

        response = client.responses.create(
            model="openai/gpt-oss-20b",
            input=prompt
        )

        sql_query = response.output_text.strip()

        # ------------------------------------------
        # Check if Groq returned nothing
        # ------------------------------------------

        if not sql_query:

            raise ValueError(
                "The LLM returned an empty SQL query."
            )

        # ------------------------------------------
        # Remove markdown code fences if present
        # ------------------------------------------

        if sql_query.startswith("```sql"):
            sql_query = sql_query[6:]

        elif sql_query.startswith("```"):
            sql_query = sql_query[3:]

        if sql_query.endswith("```"):
            sql_query = sql_query[:-3]

        sql_query = sql_query.strip()

        # ------------------------------------------
        # Check again after cleaning
        # ------------------------------------------

        if not sql_query:

            raise ValueError(
                "The LLM returned an empty SQL query "
                "after cleaning the response."
            )

        return sql_query

    except Exception as e:

        raise RuntimeError(
            f"SQL generation failed: {str(e)}"
        )


def generate_sql_from_question(question: str):

    # Get the REAL database schema
    schema = postgres.get_schema()

    # Get actual foreign-key relationships
    relationships = postgres.get_relationships()

    return generate_sql_from_context(
        question=question,
        schema=schema,
        relationships=relationships
    )

# ============================================================
# Validator
# ============================================================


def repair_sql(
    question: str,
    sql: str,
    error: str,
    schema: dict
):

    prompt = f"""
You are an SQL repair system.

The user asked:

{question}

The generated SQL was:

{sql}

The SQL validator rejected it with this error:

{error}

DATABASE SCHEMA:

{schema}

Your task is to correct the SQL.

RULES:

1. Return ONLY the corrected PostgreSQL SELECT query.
2. Only use tables and columns present in the schema.
3. Never invent tables or columns.
4. Only generate SELECT queries.
5. Do not generate INSERT, UPDATE, DELETE, DROP,
   ALTER or TRUNCATE.
6. Do not include markdown.
7. Do not explain your answer.

Return the corrected SQL.
"""

    response = client.responses.create(
        model="openai/gpt-oss-20b",
        input=prompt
    )

    repaired_sql = response.output_text.strip()

    if not repaired_sql:
        raise ValueError(
            "The SQL repair model returned an empty response."
        )

    if repaired_sql.startswith("```sql"):
        repaired_sql = repaired_sql[6:]

    elif repaired_sql.startswith("```"):
        repaired_sql = repaired_sql[3:]

    if repaired_sql.endswith("```"):
        repaired_sql = repaired_sql[:-3]

    return repaired_sql.strip()

# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/")
def root():

    return {
        "status": "online",
        "service": "AI Database Analyst"
    }


# ============================================================
# TEST DATABASE CONNECTION
# ============================================================

@app.get("/test-db")
def test_database():

    try:

        postgres.test_connection()

        return {
            "status": "success",
            "message": "PostgreSQL connection successful."
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================================
# VIEW DATABASE SCHEMA
# ============================================================

@app.get("/db-schema")
def database_schema():

    try:

        schema = postgres.get_schema()

        relationships = postgres.get_relationships()

        return {
            "status": "success",
            "schema": schema,
            "relationships": relationships
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================================
# GENERATE SQL ONLY
# ============================================================

@app.post("/generate-sql")
def generate_sql(request: QueryRequest):

    try:

        # ------------------------------------------
        # 1. Generate SQL
        # ------------------------------------------

        sql_query = generate_sql_from_question(
            request.question
        )

        # ------------------------------------------
        # 2. Get schema
        # ------------------------------------------

        schema = postgres.get_schema()

        # ------------------------------------------
        # 3. Validate SQL
        # ------------------------------------------

        is_valid, error = validate_sql_against_schema(
            sql_query,
            schema
        )

        # ------------------------------------------
        # 4. Invalid SQL
        # ------------------------------------------

        if not is_valid:

            return {
                "status": "error",
                "sql": sql_query,
                "error": error
            }

        # ------------------------------------------
        # 5. Valid SQL
        # ------------------------------------------

        return {
            "status": "success",
            "sql": sql_query,
            "message": "SQL query is valid."
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

# --------------------------------------------------------
# Validate SQL with schema
# --------------------------------------------------------

def validate_sql_against_schema(sql: str, schema: dict):

    try:

        parsed = sqlglot.parse_one(
            sql,
            dialect="postgres"
        )

        # ==========================================
        # 1. Only SELECT
        # ==========================================

        if not isinstance(parsed, exp.Select):

            return False, "Only SELECT queries are allowed."

        # ==========================================
        # 2. Get tables
        # ==========================================

        tables = list(
            parsed.find_all(exp.Table)
        )

        table_names = {
            table.name
            for table in tables
        }

        # ==========================================
        # 3. Validate tables
        # ==========================================

        for table_name in table_names:

            if table_name not in schema:

                return False, (
                    f"Table '{table_name}' "
                    "does not exist in the database."
                )

        # ==========================================
        # 4. Build table → columns mapping
        # ==========================================

        table_columns = {}

        for table_name in table_names:

            table_columns[table_name] = {
                column["column"]
                for column in schema[table_name]
            }

        # ==========================================
        # 5. Build alias mapping
        # ==========================================

        aliases = {}

        for table in tables:

            table_name = table.name

            if table.alias:
                aliases[table.alias] = table_name

        # ==========================================
        # 6. Validate columns
        # ==========================================

        for column in parsed.find_all(exp.Column):

            column_name = column.name
            table_reference = column.table

            # --------------------------------------
            # Column explicitly references a table
            # --------------------------------------

            if table_reference:

                actual_table = aliases.get(
                    table_reference,
                    table_reference
                )

                if actual_table not in table_columns:

                    return False, (
                        f"Table '{table_reference}' "
                        "does not exist."
                    )

                if column_name not in table_columns[actual_table]:

                    return False, (
                        f"Column '{column_name}' "
                        f"does not exist in table "
                        f"'{actual_table}'."
                    )

            # --------------------------------------
            # Unqualified column
            # --------------------------------------

            else:

                matching_tables = [
                    table_name
                    for table_name in table_names
                    if column_name in table_columns[table_name]
                ]

                if not matching_tables:

                    return False, (
                        f"Column '{column_name}' "
                        "does not exist in the referenced tables."
                    )

        return True, None

    except Exception as e:

        return False, f"Invalid SQL: {str(e)}"


# ============================================================
# LANGGRAPH WORKFLOW STATE
# ============================================================

class DatabaseState(TypedDict):
    question: str
    schema: Dict[str, Any]
    relationships: List[Dict[str, str]]
    sql: str
    validation_error: str
    is_valid: bool
    results: List[Dict[str, Any]]
    attempts: int


# ============================================================
# LANGGRAPH NODES
# ============================================================

def get_schema_node(state: DatabaseState):
    schema = postgres.get_schema()
    relationships = postgres.get_relationships()

    return {
        "schema": schema,
        "relationships": relationships
    }


def generate_sql_node(state: DatabaseState):
    sql_query = generate_sql_from_context(
        question=state["question"],
        schema=state["schema"],
        relationships=state["relationships"]
    )

    return {
        "sql": sql_query,
        "attempts": state.get("attempts", 0)
    }


def validate_sql_node(state: DatabaseState):
    is_valid, error = validate_sql_against_schema(
        state["sql"],
        state["schema"]
    )

    return {
        "is_valid": is_valid,
        "validation_error": error
    }


def validation_router(state: DatabaseState):
    if state["is_valid"]:
        return "execute"

    if state.get("attempts", 0) >= 2:
        return "end"

    return "repair"


def repair_sql_node(state: DatabaseState):
    repaired_sql = repair_sql(
        question=state["question"],
        sql=state["sql"],
        error=state["validation_error"],
        schema=state["schema"]
    )

    return {
        "sql": repaired_sql,
        "attempts": state.get("attempts", 0) + 1
    }


def execute_sql_node(state: DatabaseState):
    results = postgres.execute_query(
        state["sql"]
    )

    return {
        "results": results
    }


# ============================================================
# BUILD LANGGRAPH WORKFLOW
# ============================================================

builder = StateGraph(DatabaseState)

builder.add_node(
    "get_schema",
    get_schema_node
)

builder.add_node(
    "generate_sql",
    generate_sql_node
)

builder.add_node(
    "validate_sql",
    validate_sql_node
)

builder.add_node(
    "repair_sql",
    repair_sql_node
)

builder.add_node(
    "execute_sql",
    execute_sql_node
)

builder.add_edge(
    START,
    "get_schema"
)

builder.add_edge(
    "get_schema",
    "generate_sql"
)

builder.add_edge(
    "generate_sql",
    "validate_sql"
)

builder.add_conditional_edges(
    "validate_sql",
    validation_router,
    {
        "execute": "execute_sql",
        "repair": "repair_sql",
        "end": END
    }
)

builder.add_edge(
    "repair_sql",
    "validate_sql"
)

builder.add_edge(
    "execute_sql",
    END
)

graph = builder.compile()


# ============================================================
# FULL AI DATABASE QUERY
# ============================================================

@app.post("/query")
def query_database(request: QueryRequest):

    try:
        initial_state: DatabaseState = {
            "question": request.question,
            "schema": {},
            "relationships": [],
            "sql": "",
            "validation_error": "",
            "is_valid": False,
            "results": [],
            "attempts": 0
        }

        final_state = graph.invoke(
            initial_state
        )

        if not final_state["is_valid"]:
            return {
                "status": "error",
                "sql": final_state["sql"],
                "error": final_state["validation_error"],
                "attempts": final_state["attempts"]
            }

        return {
            "status": "success",
            "sql": final_state["sql"],
            "data": final_state["results"],
            "attempts": final_state["attempts"]
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )