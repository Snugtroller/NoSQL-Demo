🤖 AI Database Analyst

🗣️ Ask your PostgreSQL database questions in plain English — let AI handle the SQL.

AI Database Analyst is an AI-powered natural-language interface for PostgreSQL databases. It allows users to ask questions about their data using everyday English instead of manually writing SQL queries.

For example, instead of writing:

SELECT s.name, AVG(e.marks) AS average_marks
FROM students s
JOIN exams e
ON s.student_id = e.student_id
GROUP BY s.student_id, s.name
ORDER BY average_marks DESC
LIMIT 5;

a user can simply ask:

💬 "Who are the top 5 students based on their average exam marks?"

The system understands the question, discovers the database schema, generates PostgreSQL, validates the generated SQL, repairs invalid queries when possible, and executes only validated queries against the database.

🎯 Project Goals

The project is built around five main goals:

1. 🗣️ Natural-language interaction

Allow users to communicate with a relational database using normal language.

2. 🧠 Database-aware SQL generation

Give the LLM information about the actual database schema instead of relying entirely on its general knowledge.

3. 🛡️ SQL validation

Do not blindly execute whatever SQL the LLM produces.

4. 🔧 Automatic error recovery

When possible, use validation errors to repair an incorrect query.

5. 🔌 Modular architecture

Keep the AI workflow independent from database-specific implementation details so additional database systems can be supported later.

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
```
