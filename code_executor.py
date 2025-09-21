"""
Safe Code Executor - Executes AI-generated Python code in a controlled environment
"""

import sys
import io
import contextlib
import traceback
import pandas as pd
import numpy as np
from typing import Dict, Any
import warnings
from contextlib import redirect_stdout, redirect_stderr
import ast
import builtins

warnings.filterwarnings('ignore')


class SafeCodeExecutor:
    """Safely executes AI-generated visualization code"""
    
    def __init__(self):
        self.allowed_modules = {
            'pandas', 'pd', 'numpy', 'np', 'math', 'statistics', 
            'datetime', 'collections', 'itertools', 'operator',
            'functools', 'json', 're'
        }
        
        self.forbidden_functions = {
            'open', 'input', 'raw_input', 'file', 'execfile',
            'reload', 'eval', 'exec', 'compile',
            'exit', 'quit', 'help'
        }
    
    def is_code_safe(self, code: str) -> tuple[bool, str]:
        """Basic security check for the code"""
        try:
            # Clean the code first - remove markdown formatting if present
            clean_code = self._clean_code(code)
            
            # Parse the code to check for dangerous constructs
            tree = ast.parse(clean_code)
            
            for node in ast.walk(tree):
                # Check for dangerous function calls
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        func_name = node.func.id
                        if func_name in self.forbidden_functions:
                            # Allow 'open' in safe contexts (reading image files for display)
                            if func_name == 'open' and self._is_safe_open_call(node, tree):
                                continue
                            return False, f"Forbidden function: {func_name}"
                
                # Check for imports
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name not in self.allowed_modules:
                            # Allow specific safe modules
                            if not self._is_safe_module(alias.name):
                                return False, f"Potentially unsafe import: {alias.name}"
                
                if isinstance(node, ast.ImportFrom):
                    if node.module and not self._is_safe_module(node.module):
                        # Allow rich.console since it's used by our system
                        if node.module == "rich.console":
                            continue
                        return False, f"Potentially unsafe import from: {node.module}"
            
            return True, "Code appears safe"
            
        except SyntaxError as e:
            return False, f"Syntax error: {str(e)}"
        except Exception as e:
            return False, f"Code analysis error: {str(e)}"
    
    def _is_safe_module(self, module_name: str) -> bool:
        """Check if a module is considered safe"""
        safe_modules = [
            'pandas', 'numpy', 'math', 'statistics', 'datetime',
            'collections', 'itertools', 'operator', 'functools',
            'json', 're', 'string', 'decimal', 'fractions',
            'random', 'uuid', 'hashlib', 'base64', 'urllib.parse',
            'rich.console', 'rich.table', 'rich.panel', 'rich.text',
            'matplotlib', 'matplotlib.pyplot', 'seaborn', 'plotly.express',
            'plotly.graph_objects', 'folium', 'PIL', 'io', 'os'
        ]
        
        # Allow modules that start with safe prefixes
        safe_prefixes = [
            'pandas.', 'numpy.', 'datetime.', 'collections.',
            'matplotlib.', 'plotly.', 'folium.', 'PIL.'
        ]
        
        return (module_name in safe_modules or 
                any(module_name.startswith(prefix) for prefix in safe_prefixes))
    
    def _is_safe_open_call(self, node, tree) -> bool:
        """Check if an 'open' call is in a safe context (like reading image files)"""
        # Check if it's used for reading binary files (images)
        if len(node.args) >= 2:
            # Check if second argument is "rb" (read binary)
            if isinstance(node.args[1], ast.Constant) and node.args[1].value == "rb":
                return True
            if isinstance(node.args[1], ast.Str) and node.args[1].s == "rb":
                return True
                
        # Check if it's in a with statement context (safer file handling)
        parent = getattr(node, 'parent', None)
        if parent and isinstance(parent, ast.withitem):
            return True
            
        return False
    
    def _clean_code(self, code: str) -> str:
        """Clean code by removing markdown formatting and fixing common issues"""
        # Remove markdown code blocks
        if "```python" in code:
            code = code.split("```python")[1].split("```")[0]
        elif "```" in code:
            code = code.split("```")[1].split("```")[0]
        
        # Remove leading/trailing whitespace
        code = code.strip()
        
        return code


class CodeExecutor(SafeCodeExecutor):
    """Executes visualization code with comprehensive error handling"""
    
    def execute_code(self, code: str, df: pd.DataFrame, viz_engine, console) -> Dict[str, Any]:
        """Execute the generated code safely"""
        
        # Clean the code first
        clean_code = self._clean_code(code)
        
        # Security check
        is_safe, safety_msg = self.is_code_safe(clean_code)
        if not is_safe:
            return {
                'success': False,
                'error': f"Security check failed: {safety_msg}",
                'output': None
            }
        
        # Prepare execution environment
        execution_globals = {
            'df': df.copy(),
            'viz_engine': viz_engine,
            'console': console,
            'pd': pd,
            'np': np,
            'len': len,
            'str': str,
            'int': int,
            'float': float,
            'list': list,
            'dict': dict,
            'set': set,
            'tuple': tuple,
            'range': range,
            'enumerate': enumerate,
            'zip': zip,
            'sum': sum,
            'max': max,
            'min': min,
            'abs': abs,
            'round': round,
            'sorted': sorted,
            'reversed': reversed,
            '__builtins__': self._create_safe_builtins()
        }
        
        # Add common visualization libraries to globals
        try:
            import matplotlib.pyplot as plt
            execution_globals['plt'] = plt
        except ImportError:
            pass
            
        try:
            import folium
            from folium.plugins import MarkerCluster
            execution_globals['folium'] = folium
            execution_globals['MarkerCluster'] = MarkerCluster
        except ImportError:
            pass
            
        try:
            import seaborn as sns
            execution_globals['sns'] = sns
        except ImportError:
            pass
            
        try:
            import plotly.express as px
            import plotly.graph_objects as go
            execution_globals['px'] = px
            execution_globals['go'] = go
        except ImportError:
            pass
        
        # Capture output
        output_buffer = io.StringIO()
        error_buffer = io.StringIO()
        
        try:
            # Execute the cleaned code without capturing stdout/stderr
            # This allows Rich console output to display directly
            exec(clean_code, execution_globals)
            
            # Check for any captured output
            stdout_content = output_buffer.getvalue()
            stderr_content = error_buffer.getvalue()
            
            return {
                'success': True,
                'error': None,
                'output': stdout_content,
                'stderr': stderr_content if stderr_content else None
            }
            
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            traceback_str = traceback.format_exc()
            
            return {
                'success': False,
                'error': error_msg,
                'output': output_buffer.getvalue(),
                'traceback': traceback_str
            }
        
        finally:
            output_buffer.close()
            error_buffer.close()
    
    def _create_safe_builtins(self):
        """Create a restricted builtins environment"""
        safe_builtins = {}
        
        # Allow safe built-in functions
        safe_functions = [
            'abs', 'all', 'any', 'ascii', 'bin', 'bool', 'bytearray', 'bytes',
            'chr', 'complex', 'dict', 'dir', 'divmod', 'enumerate', 'filter',
            'float', 'format', 'frozenset', 'getattr', 'hasattr', 'hash', 'hex',
            'id', 'int', 'isinstance', 'issubclass', 'iter', 'len', 'list',
            'map', 'max', 'min', 'next', 'object', 'oct', 'ord', 'pow', 'print',
            'range', 'repr', 'reversed', 'round', 'set', 'slice', 'sorted', 'str',
            'sum', 'tuple', 'type', 'vars', 'zip', '__import__', 'Exception',
            'ValueError', 'TypeError', 'KeyError', 'IndexError', 'AttributeError'
        ]
        
        for func_name in safe_functions:
            if hasattr(builtins, func_name):
                safe_builtins[func_name] = getattr(builtins, func_name)
        
        return safe_builtins
    
    def execute_with_timeout(self, code: str, df: pd.DataFrame, viz_engine, console, timeout_seconds: int = 30) -> Dict[str, Any]:
        """Execute code with timeout (for future enhancement)"""
        # For now, just call regular execute_code
        # In a production environment, you might want to implement actual timeout functionality
        return self.execute_code(code, df, viz_engine, console)
    
    def validate_and_fix_common_issues(self, code: str) -> str:
        """Attempt to fix common code issues"""
        
        # Common fixes
        fixes = [
            # Fix common pandas import issues
            ("import pandas as pd\\n", ""),  # Remove if already available in globals
            ("import numpy as np\\n", ""),   # Remove if already available in globals
            
            # Fix common visualization issues
            ("plt.show()", "# plt.show() removed - using console output"),
            ("plt.figure(", "# plt.figure() removed"),
            
            # Fix file operations that aren't needed
            (".to_csv(", "# .to_csv() removed"),
            (".to_excel(", "# .to_excel() removed"),
        ]
        
        fixed_code = code
        for old_pattern, new_pattern in fixes:
            if old_pattern in fixed_code:
                fixed_code = fixed_code.replace(old_pattern, new_pattern)
        
        return fixed_code
    
    def get_execution_report(self, result: Dict[str, Any]) -> str:
        """Generate a human-readable execution report"""
        if result['success']:
            report = "✅ Code executed successfully\\n"
            
            if result['output']:
                report += f"📤 Output captured ({len(result['output'])} characters)\\n"
            
            if result.get('stderr'):
                report += f"⚠️  Warnings: {result['stderr'][:200]}...\\n"
                
        else:
            report = "❌ Code execution failed\\n"
            report += f"Error: {result['error']}\\n"
            
            if result.get('traceback'):
                # Show only the last few lines of traceback
                traceback_lines = result['traceback'].split('\\n')
                relevant_lines = [line for line in traceback_lines[-5:] if line.strip()]
                report += f"Traceback: {' | '.join(relevant_lines)}\\n"
        
        return report