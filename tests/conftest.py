import json
import sqlite3

import pytest


@pytest.fixture
def db_root(tmp_path):
    """A tiny BIRD-shaped layout: <root>/school/school.sqlite"""
    folder = tmp_path / "dbs" / "school"
    folder.mkdir(parents=True)
    conn = sqlite3.connect(folder / "school.sqlite")
    conn.executescript(
        """
        CREATE TABLE schools (id INTEGER PRIMARY KEY, name TEXT, county TEXT);
        CREATE TABLE scores (school_id INTEGER, AvgScrMath INTEGER,
                             FOREIGN KEY (school_id) REFERENCES schools(id));
        CREATE TABLE unrelated (x INTEGER);
        INSERT INTO schools VALUES (1,'Alpha High','Kent'),(2,'Beta High','Kent'),(3,'Gamma High','York');
        INSERT INTO scores VALUES (1,520),(2,480),(3,610);
        """
    )
    conn.commit()
    conn.close()
    return tmp_path / "dbs"


@pytest.fixture
def db_file(db_root):
    return db_root / "school" / "school.sqlite"


@pytest.fixture
def data_file(tmp_path):
    items = [
        {"question_id": 1, "db_id": "school", "difficulty": "simple",
         "question": "How many schools are in Kent county?", "evidence": "",
         "SQL": "SELECT COUNT(*) FROM schools WHERE county = 'Kent'"},
        {"question_id": 2, "db_id": "school", "difficulty": "moderate",
         "question": "Which school has the highest average math score?",
         "evidence": "average math score refers to AvgScrMath",
         "SQL": "SELECT s.name FROM schools s JOIN scores c ON c.school_id = s.id "
                "ORDER BY c.AvgScrMath DESC LIMIT 1"},
    ]
    path = tmp_path / "mini.json"
    path.write_text(json.dumps(items), encoding="utf-8")
    return path
