from rdflib import Graph, Namespace, Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD

AERO = Namespace("http://aerosentry.org/ontology#")

class AviationKnowledgeGraph:
    def __init__(self):
        self.graph = Graph()
        self.graph.bind("aero", AERO)
        self._build_domain_ontology()

    def _build_domain_ontology(self):
        # Define Taxonomy Hierarchy
        self.graph.add((AERO.EngineVibration, RDFS.subClassOf, AERO.PropulsionAnomaly))
        self.graph.add((AERO.FuelMeteringSystem, AERO.partOf, AERO.PropulsionSystem))
        self.graph.add((AERO.PropulsionAnomaly, AERO.affectsSystem, AERO.PropulsionSystem))
        self.graph.add((AERO.WeatherShear, RDFS.subClassOf, AERO.EnvironmentalHazard))
        self.graph.add((AERO.AvionicsComm, RDFS.subClassOf, AERO.OperationalComms))
        self.graph.add((AERO.HydraulicSystem, RDFS.subClassOf, AERO.AirframeSystem))

    def ingest_report(self, row: dict, concepts: list):
        rep_uri = AERO[row["report_id"].replace("-", "_")]
        self.graph.add((rep_uri, RDF.type, AERO.SafetyReport))
        self.graph.add((rep_uri, AERO.hasYear, Literal(int(row["year"]), datatype=XSD.integer)))
        self.graph.add((rep_uri, AERO.hasDate, Literal(row["date"], datatype=XSD.string)))
        self.graph.add((rep_uri, AERO.reporterRole, Literal(row["reporter_role"], datatype=XSD.string)))
        self.graph.add((rep_uri, AERO.aircraftType, Literal(row["aircraft_type"], datatype=XSD.string)))
        self.graph.add((rep_uri, AERO.flightPhase, Literal(row["phase_of_flight"], datatype=XSD.string)))

        for c in concepts:
            clean_c = c.split(":")[-1]
            self.graph.add((rep_uri, AERO.exhibitsConcept, AERO[clean_c]))

    def query_latent_signals_sparql(self) -> list:
        """Executes deterministic SPARQL query to find latent concept clusters across reporter roles & years."""
        query = """
        PREFIX aero: <http://aerosentry.org/ontology#>
        SELECT ?concept ?aircraft (COUNT(DISTINCT ?report) AS ?reportCount) (COUNT(DISTINCT ?role) AS ?sourceDiversity)
        WHERE {
            ?report a aero:SafetyReport ;
                    aero:exhibitsConcept ?concept ;
                    aero:aircraftType ?aircraft ;
                    aero:reporterRole ?role .
        }
        GROUP BY ?concept ?aircraft
        HAVING (COUNT(DISTINCT ?report) >= 2)
        ORDER BY DESC(?reportCount)
        """
        results = []
        for row in self.graph.query(query):
            results.append({
                "concept": str(row.concept).split("#")[-1],
                "aircraft": str(row.aircraft),
                "report_count": int(row.reportCount),
                "independent_sources": int(row.sourceDiversity)
            })
        return results

    def export_triples_sample(self, limit: int = 25) -> list:
        triples = []
        for s, p, o in list(self.graph)[:limit]:
            triples.append({
                "subject": str(s).split("#")[-1],
                "predicate": str(p).split("#")[-1].split("/")[-1],
                "object": str(o).split("#")[-1]
            })
        return triples
