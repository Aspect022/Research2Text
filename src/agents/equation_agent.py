"""
Agent 5: Equation Agent
Responsibility: Convert mathematical formulations to computational representations
"""

from typing import Dict, Any, List
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from equation_parser import normalize_equation_strings, to_sympy
from .base import BaseAgent, AgentMessage, AgentResponse


class EquationAgent(BaseAgent):
    """Agent for processing mathematical equations."""
    
    def __init__(self):
        super().__init__("equation", "Equation Agent")
    
    def process(self, message: AgentMessage) -> AgentResponse:
        """Convert equation to symbolic and differentiable representations."""
        payload = message.payload
        equation = payload.get("equation", "")
        eq_format = payload.get("format", "latex")
        
        if not equation:
            return AgentResponse(
                success=False,
                error="Missing 'equation' in payload"
            )
        
        try:
            # Normalize equation string
            normalized = normalize_equation_strings([equation])[0] if equation else ""
            
            # None when the text is a name or uses notation the parser does not know
            sympy_expr = to_sympy(normalized)

            return AgentResponse(
                success=True,
                data={
                    "original": equation,
                    "normalized": normalized,
                    "sympy": str(sympy_expr) if sympy_expr is not None else None,
                    "format": eq_format
                }
            )
        except Exception as e:
            return AgentResponse(
                success=False,
                error=f"Equation processing failed: {str(e)}"
            )
    
    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "description": "Convert equations from LaTeX to SymPy",
            "input_formats": ["latex", "text"],
            "output_formats": ["sympy"],
        }

