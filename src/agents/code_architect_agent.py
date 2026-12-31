"""
Agent 7: Code Architect Agent
Responsibility: Synthesize complete executable Python projects
"""

from typing import Dict, Any, List
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from code_generator import generate_code, is_template
from schemas import MethodStruct, GeneratedFile
from .base import BaseAgent, AgentMessage, AgentResponse


class CodeArchitectAgent(BaseAgent):
    """Agent for synthesizing complete executable Python projects."""
    
    def __init__(self):
        super().__init__("code_architect", "Code Architect Agent")
    
    def process(self, message: AgentMessage) -> AgentResponse:
        """Generate complete Python project from method structure."""
        payload = message.payload
        method_struct = payload.get("method_struct", {})
        equations = payload.get("equations", [])
        datasets = payload.get("datasets", {})
        
        if not method_struct:
            return AgentResponse(
                success=False,
                error="Missing 'method_struct' in payload"
            )
        
        try:
            # Convert dict to MethodStruct if needed
            if isinstance(method_struct, dict):
                method_struct = MethodStruct(**method_struct)
            
            # Pass paper text for full context code generation
            paper_text = payload.get("paper_text", "")
            generated_files = generate_code(method_struct, paper_text=paper_text)
            from_template = is_template(method_struct, generated_files)
            
            # Add dataset loader if datasets were found
            if datasets and datasets.get("loaders"):
                for loader_info in datasets["loaders"]:
                    generated_files.append(GeneratedFile(
                        path="load_" + re.sub(r"\W+", "_", str(loader_info.get("dataset") or "dataset")) + ".py",
                        content=loader_info.get("code", "")
                    ))
            
            # Add requirements.txt
            requirements = self._generate_requirements(generated_files)
            if not any(f.path == "requirements.txt" for f in generated_files):
                generated_files.append(GeneratedFile(
                    path="requirements.txt",
                    content=requirements
                ))
            
            return AgentResponse(
                success=True,
                data={
                    "files": [{"path": f.path, "content": f.content} for f in generated_files],
                    "file_count": len(generated_files),
                    "from_template": from_template,
                }
            )
        except Exception as e:
            return AgentResponse(
                success=False,
                error=f"Code generation failed: {str(e)}"
            )
    
    def _generate_requirements(self, files: List[GeneratedFile]) -> str:
        """Generate requirements.txt based on imports in generated files."""
        imports = set()
        for file in files:
            content = file.content
            # Simple import detection
            for line in content.split("\n"):
                line = line.strip()
                if line.startswith("import ") or line.startswith("from "):
                    module = line.split()[1].split(".")[0]
                    imports.add(module)
        
        # Map common imports to package names
        package_map = {
            "torch": "torch",
            "numpy": "numpy",
            "sympy": "sympy",
            "torchvision": "torchvision",
            "torch_geometric": "torch-geometric",
            "PIL": "pillow",
            "sklearn": "scikit-learn"
        }
        
        requirements = []
        for imp in imports:
            if imp in package_map:
                requirements.append(package_map[imp])
        
        return "\n".join(sorted(requirements)) + "\n"
    
    def get_capabilities(self) -> Dict[str, Any]:
        return {
            "description": "Synthesize complete executable Python projects",
            "generated_files": ["model.py", "train.py", "dataset_loader.py", "requirements.txt"],
            "code_quality": "Checked by the validator agent, which runs the code"
        }

