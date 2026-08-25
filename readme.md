# AI Database Analyst

An AI-powered natural language interface for querying PostgreSQL databases.

The system allows users to ask questions about their database using natural language instead of manually writing SQL. An LLM converts the question into PostgreSQL, while schema-aware validation checks the generated query before it reaches the database.

## Features

- Natural language to SQL generation using an LLM
- Automatic PostgreSQL schema discovery
- Automatic foreign-key relationship discovery
- Schema-aware SQL validation
- Detection of invalid tables and columns
- SELECT-only query enforcement
- Automatic SQL repair for validation failures
- PostgreSQL database connector abstraction
- FastAPI REST API
- LangGraph workflow orchestration
- Secure separation between database credentials and LLM prompts

## Architecture

```text
                         User Question
                              |
                              v
                       +-------------+
                       |   FastAPI   |
                       +------+------+
                              |
                              v
                     +----------------+
                     | LangGraph      |
                     | Workflow       |
                     +-------+--------+
                             |
                             v
                    +------------------+
                    | Schema Discovery |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    |   SQL Generator  |
                    |      (LLM)       |
                    +--------+---------+
                             |
                             v
                    +------------------+
                    |  SQL Validator   |
                    +--------+---------+
                             |
                   +---------+---------+
                   |                   |
                Valid                Invalid
                   |                   |
                   v                   v
             Execute SQL         SQL Repair
                   |                   |
                   |                   v
                   |              Validation
                   |                   |
                   +---------<---------+
                   |
                   v
             PostgreSQL
                   |
                   v
                Results