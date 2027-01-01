"""
Orchestration layer for managing multi-agent workflow.
Coordinates task dispatch, result aggregation, and error recovery.
"""

from typing import Callable, Dict, List, Optional, Any
from pathlib import Path
import time
import logging

from .base import BaseAgent, AgentMessage, AgentResponse
from .ingest_agent import IngestAgent
from .vision_agent import VisionAgent
from .chunking_agent import ChunkingAgent
from .method_extractor_agent import MethodExtractorAgent
from .equation_agent import EquationAgent
from .dataset_loader_agent import DatasetLoaderAgent
from .code_architect_agent import CodeArchitectAgent
from .graph_builder_agent import GraphBuilderAgent
from .validator_agent import ValidatorAgent
from .cleaner_agent import CleanerAgent

logger = logging.getLogger(__name__)


class Orchestrator:
    """
    Central coordinator for the multi-agent system.
    Manages workflow, task dispatch, result aggregation, and error recovery.
    """
    
    def __init__(self, on_event: Optional[Callable[[Dict[str, Any]], None]] = None):
        """
        Args:
            on_event: Called when an agent starts and finishes, with its id,
                state ("running", "done" or "failed") and time taken.
        """
        self._on_event = on_event
        self.agents: Dict[str, BaseAgent] = {}
        self._initialize_agents()
    
    def _initialize_agents(self):
        """Initialize all specialized agents."""
        self.agents["ingest"] = IngestAgent()
        self.agents["vision"] = VisionAgent()
        self.agents["chunking"] = ChunkingAgent()
        self.agents["method_extractor"] = MethodExtractorAgent()
        self.agents["equation"] = EquationAgent()
        self.agents["dataset_loader"] = DatasetLoaderAgent()
        self.agents["code_architect"] = CodeArchitectAgent()
        self.agents["graph_builder"] = GraphBuilderAgent()
        self.agents["validator"] = ValidatorAgent()
        self.agents["cleaner"] = CleanerAgent()
    
    def dispatch(self, agent_id: str, message: AgentMessage) -> AgentResponse:
        """
        Dispatch a message to a specific agent.
        
        Args:
            agent_id: ID of the target agent
            message: Message to send
            
        Returns:
            AgentResponse from the agent
        """
        if agent_id not in self.agents:
            return AgentResponse(
                success=False,
                error=f"Agent '{agent_id}' not found. Available: {list(self.agents.keys())}"
            )
        
        agent = self.agents[agent_id]
        if not agent.validate_message(message):
            return AgentResponse(
                success=False,
                error=f"Message validation failed for agent '{agent_id}'"
            )
        
        start_time = time.time()
        self._emit(agent_id, "running")
        try:
            logger.info(f"[Orchestrator] Dispatching to '{agent_id}'...")
            response = agent.process(message)
            response.processing_time = time.time() - start_time
            logger.info(f"[Orchestrator] '{agent_id}' completed in {response.processing_time:.2f}s (success={response.success})")
            if not response.success:
                logger.warning(f"[Orchestrator] '{agent_id}' failed: {response.error}")
            self._emit(agent_id, "done" if response.success else "failed", response.processing_time)
            return response
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"[Orchestrator] '{agent_id}' raised exception after {elapsed:.2f}s: {e}")
            self._emit(agent_id, "failed", elapsed)
            return AgentResponse(
                success=False,
                error=f"Agent '{agent_id}' raised exception: {str(e)}",
                processing_time=elapsed
            )
    
    def _emit(self, agent_id: str, state: str, seconds: Optional[float] = None) -> None:
        if self._on_event:
            self._on_event({"agent": agent_id, "state": state, "seconds": seconds})

    def process_paper(self, pdf_path: Optional[Path] = None, paper_base: Optional[str] = None, text: Optional[str] = None) -> Dict[str, Any]:
        """
        Process a research paper through the complete pipeline.
        This is the main entry point for paper processing.
        
        Args:
            pdf_path: Path to the PDF file (optional if text is provided)
            paper_base: Optional base name for the paper
            text: Optional pre-extracted text (if PDF not available)
            
        Returns:
            Dictionary containing all extracted information and generated artifacts
        """
        if pdf_path is None and text is None:
            return {
                "paper_base": paper_base or "unknown",
                "stages": {},
                "errors": ["Either pdf_path or text must be provided"]
            }
        
        if paper_base is None:
            if pdf_path:
                paper_base = pdf_path.stem
            else:
                paper_base = "unknown"
        
        results = {
            "paper_base": paper_base,
            "pdf_path": str(pdf_path) if pdf_path else None,
            "stages": {},
            "errors": []
        }
        
        # ──────────────────────────────────────────────
        # Stage 1: Document Ingestion
        # ──────────────────────────────────────────────
        logger.info(f"[Pipeline] Stage 1: Ingestion for '{paper_base}'")
        if pdf_path and pdf_path.exists():
            ingest_msg = AgentMessage(
                agent_id="orchestrator",
                message_type="request",
                payload={"pdf_path": str(pdf_path), "paper_base": paper_base}
            )
        elif text:
            ingest_msg = AgentMessage(
                agent_id="orchestrator",
                message_type="request",
                payload={"text": text, "paper_base": paper_base}
            )
        else:
            results["errors"].append("No PDF path or text provided")
            return results
        
        ingest_response = self.dispatch("ingest", ingest_msg)
        results["stages"]["ingestion"] = ingest_response.model_dump()
        
        if not ingest_response.success:
            results["errors"].append(f"Ingestion failed: {ingest_response.error}")
            # Try to continue with raw text if available
            if not text:
                return results
            extracted_text = text
        else:
            extracted_text = ingest_response.data.get("text", text or "")
        
        images = ingest_response.data.get("images", [])
        tables_from_ingest = ingest_response.data.get("tables", [])
        equations_from_ingest = ingest_response.data.get("equations", [])
        metadata = ingest_response.data.get("metadata", {})
        
        # ──────────────────────────────────────────────
        # Stage 2: Vision Processing (batch mode with images + tables)
        # ──────────────────────────────────────────────
        logger.info(f"[Pipeline] Stage 2: Vision Processing ({len(images)} images, {len(tables_from_ingest)} tables)")
        vision_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"images": images, "tables": tables_from_ingest}
        )
        vision_response = self.dispatch("vision", vision_msg)
        results["stages"]["vision"] = vision_response.model_dump()
        
        # ──────────────────────────────────────────────
        # Stage 3: Chunking
        # ──────────────────────────────────────────────
        logger.info(f"[Pipeline] Stage 3: Chunking ({len(extracted_text)} chars)")
        chunking_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"text": extracted_text, "paper_base": paper_base}
        )
        chunking_response = self.dispatch("chunking", chunking_msg)
        results["stages"]["chunking"] = chunking_response.model_dump()
        
        chunks = chunking_response.data.get("chunks", [])
        
        # ──────────────────────────────────────────────
        # Stage 4: Method Extraction
        # ──────────────────────────────────────────────
        logger.info(f"[Pipeline] Stage 4: Method Extraction")
        method_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"text": extracted_text, "chunks": chunks}
        )
        method_response = self.dispatch("method_extractor", method_msg)
        results["stages"]["method_extraction"] = method_response.model_dump()
        
        if not method_response.success:
            results["errors"].append(f"Method extraction failed: {method_response.error}")
            return results
            
        method_struct = method_response.data.get("method_struct", {})
        # ──────────────────────────────────────────────
        # Stage 5: Equation Processing
        # Merge equations from ingestion (MinerU) + method extraction
        # ──────────────────────────────────────────────
        equations = list(dict.fromkeys(method_struct.get("equations", []) + equations_from_ingest))
        logger.info(f"[Pipeline] Stage 5: Equation Processing ({len(equations)} equations)")
        equation_results = []
        for eq in equations:
            eq_msg = AgentMessage(
                agent_id="orchestrator",
                message_type="request",
                payload={"equation": eq, "format": "latex"}
            )
            eq_response = self.dispatch("equation", eq_msg)
            equation_results.append(eq_response.model_dump())
        results["stages"]["equations"] = equation_results
        
        # ──────────────────────────────────────────────
        # Stage 6: Dataset Processing
        # ──────────────────────────────────────────────
        datasets = method_struct.get("datasets", [])
        logger.info(f"[Pipeline] Stage 6: Dataset Processing ({len(datasets)} datasets)")
        dataset_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"datasets": datasets}
        )
        dataset_response = self.dispatch("dataset_loader", dataset_msg)
        results["stages"]["datasets"] = dataset_response.model_dump()
        
        # ──────────────────────────────────────────────
        # Stage 7: Code Generation
        # ──────────────────────────────────────────────
        logger.info(f"[Pipeline] Stage 7: Code Generation")
        code_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={
                "method_struct": method_struct,
                "equations": [r.get("data", {}) for r in equation_results if r.get("success")],
                "datasets": dataset_response.data,
                "paper_text": method_response.data.get("method_text") or extracted_text,
            }
        )
        code_response = self.dispatch("code_architect", code_msg)
        results["stages"]["code_generation"] = code_response.model_dump()
        
        # ──────────────────────────────────────────────
        # Stage 8: Knowledge Graph Construction
        # ──────────────────────────────────────────────
        logger.info(f"[Pipeline] Stage 8: Knowledge Graph Construction")
        graph_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={
                "paper_base": paper_base,
                "method_struct": method_struct,
                "chunks": chunks,
                "equations": equation_results,
                "datasets": datasets
            }
        )
        graph_response = self.dispatch("graph_builder", graph_msg)
        results["stages"]["knowledge_graph"] = graph_response.model_dump()
        
        # ──────────────────────────────────────────────
        # Stage 9: Validation
        # ──────────────────────────────────────────────
        generated_files = code_response.data.get("files", [])
        logger.info(f"[Pipeline] Stage 9: Validation ({len(generated_files)} files)")
        if generated_files:
            validation_msg = AgentMessage(
                agent_id="orchestrator",
                message_type="request",
                payload={"files": generated_files}
            )
            validation_response = self.dispatch("validator", validation_msg)
            results["stages"]["validation"] = validation_response.model_dump()

            # The validator may have repaired the code, so hand back that version.
            execution = validation_response.data.get("execution") or {}
            if execution.get("files"):
                results["stages"]["code_generation"]["data"]["files"] = execution["files"]
        
        logger.info(f"[Pipeline] Complete for '{paper_base}'. Errors: {len(results['errors'])}")
        return results

    def process_paper_to_knowledge_graph(
        self,
        pdf_path: Optional[Path] = None,
        paper_base: Optional[str] = None,
        text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process paper up to knowledge graph construction (no code generation).

        This is Stage 1 of the new workflow:
        1. Ingestion
        2. Vision Processing
        3. Chunking
        4. Method Extraction
        5. Equation Processing
        6. Dataset Processing
        7. Knowledge Graph Construction

        Returns:
            Results with method_struct, equations, datasets, knowledge_graph
        """
        if pdf_path is None and text is None:
            return {
                "paper_base": paper_base or "unknown",
                "stages": {},
                "errors": ["Either pdf_path or text must be provided"],
                "ready_for_code_gen": False
            }

        if paper_base is None:
            if pdf_path:
                paper_base = pdf_path.stem
            else:
                paper_base = "unknown"

        results = {
            "paper_base": paper_base,
            "pdf_path": str(pdf_path) if pdf_path else None,
            "stages": {},
            "errors": [],
            "ready_for_code_gen": False,
            "method_struct": None,
            "equations": [],
            "datasets": [],
            "knowledge_graph": None
        }

        # Stage 1: Document Ingestion
        logger.info(f"[Pipeline-Stage1] Ingestion for '{paper_base}'")
        if pdf_path and pdf_path.exists():
            ingest_msg = AgentMessage(
                agent_id="orchestrator",
                message_type="request",
                payload={"pdf_path": str(pdf_path), "paper_base": paper_base}
            )
        elif text:
            ingest_msg = AgentMessage(
                agent_id="orchestrator",
                message_type="request",
                payload={"text": text, "paper_base": paper_base}
            )
        else:
            results["errors"].append("No PDF path or text provided")
            return results

        ingest_response = self.dispatch("ingest", ingest_msg)
        results["stages"]["ingestion"] = ingest_response.model_dump()

        if not ingest_response.success:
            results["errors"].append(f"Ingestion failed: {ingest_response.error}")
            if not text:
                return results
            extracted_text = text
        else:
            extracted_text = ingest_response.data.get("text", text or "")

        images = ingest_response.data.get("images", [])
        tables_from_ingest = ingest_response.data.get("tables", [])
        equations_from_ingest = ingest_response.data.get("equations", [])

        # Stage 2: Vision Processing
        logger.info(f"[Pipeline-Stage1] Vision Processing ({len(images)} images)")
        vision_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"images": images, "tables": tables_from_ingest}
        )
        vision_response = self.dispatch("vision", vision_msg)
        results["stages"]["vision"] = vision_response.model_dump()

        # Stage 3: Chunking
        logger.info(f"[Pipeline-Stage1] Chunking")
        chunking_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"text": extracted_text, "paper_base": paper_base}
        )
        chunking_response = self.dispatch("chunking", chunking_msg)
        results["stages"]["chunking"] = chunking_response.model_dump()
        chunks = chunking_response.data.get("chunks", [])

        # Stage 4: Method Extraction
        logger.info(f"[Pipeline-Stage1] Method Extraction")
        method_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"text": extracted_text, "chunks": chunks}
        )
        method_response = self.dispatch("method_extractor", method_msg)
        results["stages"]["method_extraction"] = method_response.model_dump()

        if not method_response.success:
            results["errors"].append(f"Method extraction failed: {method_response.error}")
            return results

        method_struct = method_response.data.get("method_struct", {})
        results["method_struct"] = method_struct
        results["method_text"] = method_response.data.get("method_text", "")

        # Stage 5: Equation Processing
        equations = list(dict.fromkeys(method_struct.get("equations", []) + equations_from_ingest))
        logger.info(f"[Pipeline-Stage1] Equation Processing ({len(equations)} equations)")
        equation_results = []
        for eq in equations:
            eq_msg = AgentMessage(
                agent_id="orchestrator",
                message_type="request",
                payload={"equation": eq, "format": "latex"}
            )
            eq_response = self.dispatch("equation", eq_msg)
            equation_results.append(eq_response.model_dump())
        results["stages"]["equations"] = equation_results
        results["equations"] = equation_results

        # Stage 6: Dataset Processing
        datasets = method_struct.get("datasets", [])
        logger.info(f"[Pipeline-Stage1] Dataset Processing ({len(datasets)} datasets)")
        dataset_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"datasets": datasets}
        )
        dataset_response = self.dispatch("dataset_loader", dataset_msg)
        results["stages"]["datasets"] = dataset_response.model_dump()
        results["datasets"] = dataset_response.data

        # Stage 7: Knowledge Graph Construction
        logger.info(f"[Pipeline-Stage1] Knowledge Graph Construction")
        graph_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={
                "paper_base": paper_base,
                "method_struct": method_struct,
                "chunks": chunks,
                "equations": equation_results,
                "datasets": datasets
            }
        )
        graph_response = self.dispatch("graph_builder", graph_msg)
        results["stages"]["knowledge_graph"] = graph_response.model_dump()
        results["knowledge_graph"] = graph_response.data

        # Mark as ready for code generation
        results["ready_for_code_gen"] = len(results["errors"]) == 0
        results["extracted_text"] = extracted_text

        logger.info(f"[Pipeline-Stage1] Complete. Ready for code gen: {results['ready_for_code_gen']}")
        return results

    def generate_code(
        self,
        paper_base: str,
        method_struct: Dict[str, Any],
        equations: List[Dict],
        datasets: Dict[str, Any],
        paper_text: str
    ) -> Dict[str, Any]:
        """
        Generate code from extracted method information.

        This is Stage 2 of the new workflow.

        Returns:
            Code generation results with files
        """
        logger.info(f"[Pipeline-Stage2] Code Generation for '{paper_base}'")

        code_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={
                "method_struct": method_struct,
                "equations": equations,
                "datasets": datasets,
                "paper_text": paper_text,
            }
        )
        code_response = self.dispatch("code_architect", code_msg)

        results = {
            "paper_base": paper_base,
            "stage": "code_generation",
            "code_generation": code_response.model_dump(),
            "files": code_response.data.get("files", []),
            "success": code_response.success,
            "error": code_response.error if not code_response.success else None
        }

        logger.info(f"[Pipeline-Stage2] Complete. Generated {len(results['files'])} files")
        return results

    def run_sandbox_validation(
        self,
        paper_base: str,
        files: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Run sandbox validation on generated code.

        This is Stage 3 of the new workflow.

        Returns:
            Validation results with execution output
        """
        logger.info(f"[Pipeline-Stage3] Sandbox Validation for '{paper_base}'")

        if not files:
            return {
                "paper_base": paper_base,
                "stage": "validation",
                "success": False,
                "error": "No files to validate"
            }

        validation_msg = AgentMessage(
            agent_id="orchestrator",
            message_type="request",
            payload={"files": files, "paper_base": paper_base}
        )
        validation_response = self.dispatch("validator", validation_msg)

        results = {
            "paper_base": paper_base,
            "stage": "validation",
            "validation": validation_response.model_dump(),
            "success": validation_response.success,
            "error": validation_response.error if not validation_response.success else None
        }

        logger.info(f"[Pipeline-Stage3] Complete. Success: {results['success']}")
        return results

    def get_agent_status(self) -> Dict[str, Any]:
        """Get status and capabilities of all agents."""
        return {
            agent_id: {
                "name": agent.agent_name,
                "capabilities": agent.get_capabilities()
            }
            for agent_id, agent in self.agents.items()
        }
