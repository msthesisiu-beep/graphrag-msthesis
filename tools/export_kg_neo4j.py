#!/usr/bin/env python3
"""Load the verified, provenance-tracked KG (graph.pkl from 06_build_kg.py build) into Neo4j.

Lives outside the skill scripts folder on purpose: the exploratory runner hashes every
script there, so adding files to it would invalidate a prepared experiment.

Connection settings come from the environment (or an env file via --env-file):
  NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE

  python tools/export_kg_neo4j.py --kg-dir work_tspec17/ai_experiments/<hash>/kg \
      --env-file ~/.config/thesis/neo4j.env [--wipe]

Model (all nodes/edges carry `experiment` so several runs can coexist):
  (:Entity:<EntityType> {key, id, names, type, experiment})
  (:Entity)-[:<RELATION> {triple_id, relation, s_name, o_name, passage_id, spec, version, clause}]->(:Entity)
  (:Passage {key, passage_id, spec, version, clause, experiment})
  (:Entity)-[:MENTIONED_IN {triple_id}]->(:Passage)
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
from collections import defaultdict
from pathlib import Path

from neo4j import GraphDatabase

IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
BATCH = 1000


def load_env_file(path: Path) -> None:
    for line in path.expanduser().read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def ident(value: str, kind: str) -> str:
    if not IDENT.match(value or ""):
        raise ValueError(f"Unsafe {kind} name for Cypher: {value!r}")
    return value


def batches(rows: list, size: int = BATCH):
    for start in range(0, len(rows), size):
        yield rows[start:start + size]


def export(graph, experiment: str, session, wipe: bool) -> dict:
    session.run("CREATE CONSTRAINT kg_entity_key IF NOT EXISTS FOR (n:Entity) REQUIRE n.key IS UNIQUE")
    session.run("CREATE CONSTRAINT kg_passage_key IF NOT EXISTS FOR (p:Passage) REQUIRE p.key IS UNIQUE")
    session.run("CREATE INDEX kg_entity_experiment IF NOT EXISTS FOR (n:Entity) ON (n.experiment)")
    if wipe:
        for label in ("Entity", "Passage"):
            session.run(f"""MATCH (n:{label} {{experiment: $e}})
                            CALL (n) {{ DETACH DELETE n }} IN TRANSACTIONS OF 5000 ROWS""", e=experiment)

    nodes_by_type = defaultdict(list)
    for node, data in graph.nodes(data=True):
        node_type = ident(data.get("type") or "Entity", "entity type")
        nodes_by_type[node_type].append({"key": f"{experiment}|{node}", "id": node,
                                         "names": list(data.get("names", [])), "type": node_type})
    for node_type, rows in nodes_by_type.items():
        for chunk in batches(rows):
            session.run(f"""UNWIND $rows AS r
                MERGE (n:Entity {{key: r.key}})
                SET n:{node_type}, n.id = r.id, n.names = r.names, n.type = r.type, n.experiment = $e""",
                        rows=chunk, e=experiment)

    edges_by_rel, passages, mentions = defaultdict(list), {}, []
    for s, o, data in graph.edges(data=True):
        rel = ident(data["relation"], "relation").upper()
        edges_by_rel[rel].append({"s": f"{experiment}|{s}", "o": f"{experiment}|{o}", "triple_id": data["triple_id"],
                                  "relation": data["relation"], "s_name": data["s_name"], "o_name": data["o_name"],
                                  "passage_id": data["passage_id"], "spec": data["spec"],
                                  "version": data["version"], "clause": data["clause"]})
        pkey = f"{experiment}|{data['passage_id']}"
        passages[pkey] = {"key": pkey, "passage_id": data["passage_id"], "spec": data["spec"],
                          "version": data["version"], "clause": data["clause"]}
        for endpoint in (s, o):
            mentions.append({"n": f"{experiment}|{endpoint}", "p": pkey, "triple_id": data["triple_id"]})

    for rel, rows in edges_by_rel.items():
        for chunk in batches(rows):
            session.run(f"""UNWIND $rows AS r
                MATCH (s:Entity {{key: r.s}}), (o:Entity {{key: r.o}})
                MERGE (s)-[e:{rel} {{triple_id: r.triple_id}}]->(o)
                SET e += r {{.relation, .s_name, .o_name, .passage_id, .spec, .version, .clause}},
                    e.experiment = $e, e.verified = true""", rows=chunk, e=experiment)
    for chunk in batches(list(passages.values())):
        session.run("""UNWIND $rows AS r MERGE (p:Passage {key: r.key})
            SET p += r {.passage_id, .spec, .version, .clause}, p.experiment = $e""", rows=chunk, e=experiment)
    for chunk in batches(mentions):
        session.run("""UNWIND $rows AS r
            MATCH (n:Entity {key: r.n}), (p:Passage {key: r.p})
            MERGE (n)-[m:MENTIONED_IN {triple_id: r.triple_id}]->(p)""", rows=chunk)

    counts = session.run("""MATCH (n:Entity {experiment: $e}) WITH count(n) AS nodes
        OPTIONAL MATCH (:Entity {experiment: $e})-[r {experiment: $e}]->(:Entity) RETURN nodes, count(r) AS edges""",
                         e=experiment).single()
    return {"nodes": counts["nodes"], "edges": counts["edges"], "passages": len(passages)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kg-dir", type=Path, required=True, help="Directory containing graph.pkl")
    parser.add_argument("--env-file", type=Path, help="Optional KEY=VALUE file with NEO4J_* settings")
    parser.add_argument("--experiment", help="Namespace tag (default: experiment hash folder name)")
    parser.add_argument("--wipe", action="store_true", help="Delete this experiment's nodes before loading")
    args = parser.parse_args()
    if args.env_file:
        load_env_file(args.env_file)
    with (args.kg_dir / "graph.pkl").open("rb") as handle:
        graph = pickle.load(handle)
    experiment = args.experiment or args.kg_dir.resolve().parent.name
    driver = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
                                  auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]))
    with driver, driver.session(database=os.environ.get("NEO4J_DATABASE", "neo4j")) as session:
        result = export(graph, experiment, session, args.wipe)
    expected = {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}
    print(f"Neo4j [{experiment}]: {result}; graph.pkl: {expected}")
    if (result["nodes"], result["edges"]) != (expected["nodes"], expected["edges"]):
        raise SystemExit("Neo4j counts do not match graph.pkl")


if __name__ == "__main__":
    main()
