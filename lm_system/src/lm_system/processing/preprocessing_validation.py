"""Validation functions for preprocessed datasets.

This module provides quality checks and validation for preprocessed output files.
"""
import re
from pathlib import Path
from typing import Dict, List, Any, Optional
import lm_system.settings as cfg

logger = cfg.MODULE_LOG


def validate_output(
    output_file_path: Path,
    expected_paragraphs: Optional[int] = None,
    check_bos_eos: bool = True,
    check_file_size: bool = True,
    tolerance_fraction: float = 0.05
) -> Dict[str, Any]:
    """Validate preprocessed output file (integration: finewiki / gutenberg-books).
    
    Args:
        output_file_path: Path to preprocessed output file
        expected_paragraphs: Optional expected paragraph count (check within tolerance_fraction)
        check_bos_eos: If True, check each non-empty line has [BOS]...[EOS]
        check_file_size: If True, require file non-empty
        tolerance_fraction: Allowed deviation for paragraph count (e.g. 0.05 = 5%)
        
    Returns:
        Dict with valid, file_exists, paragraph_count, bos_eos_valid, errors (list of strings)
    """
    errors: List[str] = []
    file_exists = output_file_path.exists() and output_file_path.is_file()
    if not file_exists:
        return {
            "valid": False,
            "file_exists": False,
            "paragraph_count": 0,
            "bos_eos_valid": False,
            "errors": ["File does not exist or is not a file"]
        }
    
    if check_file_size and output_file_path.stat().st_size == 0:
        errors.append("File is empty")
        return {
            "valid": False,
            "file_exists": True,
            "paragraph_count": 0,
            "bos_eos_valid": False,
            "errors": errors
        }
    
    paragraph_count = 0
    bos_eos_valid = True
    
    try:
        with open(output_file_path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                paragraph_count += 1
                if check_bos_eos:
                    if not line.startswith("[BOS]"):
                        bos_eos_valid = False
                        if len(errors) < 20:
                            errors.append(f"Line (paragraph {paragraph_count}): Missing [BOS]")
                    if not line.endswith("[EOS]"):
                        bos_eos_valid = False
                        if len(errors) < 20:
                            errors.append(f"Line (paragraph {paragraph_count}): Missing [EOS]")
        
        if expected_paragraphs is not None and expected_paragraphs > 0:
            delta = abs(paragraph_count - expected_paragraphs)
            if delta / expected_paragraphs > tolerance_fraction:
                errors.append(
                    f"Paragraph count {paragraph_count} outside tolerance "
                    f"(expected ~{expected_paragraphs}, {tolerance_fraction*100:.0f}%)"
                )
        
        valid = len(errors) == 0 and (not check_bos_eos or bos_eos_valid)
        return {
            "valid": valid,
            "file_exists": True,
            "paragraph_count": paragraph_count,
            "bos_eos_valid": bos_eos_valid,
            "errors": errors
        }
    except Exception as e:
        logger.error(f"Error during validate_output: {e}")
        return {
            "valid": False,
            "file_exists": True,
            "paragraph_count": paragraph_count,
            "bos_eos_valid": False,
            "errors": errors + [str(e)]
        }


def verify_preprocessed_file(file_path: Path, sample_size: int = 100) -> Dict[str, Any]:
    """Verify quality of preprocessed file.
    
    Args:
        file_path: Path to preprocessed file
        sample_size: Number of lines to check (0 = check all)
        
    Returns:
        Dictionary with quality information
    """
    issues = []
    checked_lines = 0
    total_paragraphs = 0
    missing_bos = 0
    missing_eos = 0
    reference_patterns = 0
    box_characters = 0
    
    if not file_path.exists():
        return {
            "quality": "error",
            "error": "File not found",
            "total_checked": 0,
            "issues": ["File does not exist"]
        }
    
    try:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            lines = []
            for line in f:
                line = line.strip()
                if line:  # Only check non-empty lines
                    lines.append(line)
                    total_paragraphs += 1
                    
                    if sample_size > 0 and len(lines) >= sample_size:
                        break
            
            checked_lines = len(lines)
            
            # Check each line
            for i, line in enumerate(lines, 1):
                # Check BOS marker
                if not line.startswith("[BOS]"):
                    missing_bos += 1
                    issues.append(f"Line {i}: Missing BOS marker")
                
                # Check EOS marker
                if not line.endswith("[EOS]"):
                    missing_eos += 1
                    issues.append(f"Line {i}: Missing EOS marker")
                
                # Check for reference patterns [123]
                if re.search(r'\[\s*\d+\s*\]', line):
                    reference_patterns += 1
                    if len(issues) < 20:  # Limit issue reporting
                        issues.append(f"Line {i}: Contains reference marker [number]")
                
                # Check for box characters
                box_chars = ['┌', '┐', '└', '┘', '│', '─', '├', '┤', '┬', '┴']
                if any(char in line for char in box_chars):
                    box_characters += 1
                    if len(issues) < 20:  # Limit issue reporting
                        issues.append(f"Line {i}: Contains box drawing characters")
        
        # Determine quality status
        if len(issues) == 0:
            quality = "good"
        elif len(issues) < 10:
            quality = "acceptable"
        else:
            quality = "needs_review"
        
        return {
            "quality": quality,
            "total_checked": checked_lines,
            "total_paragraphs": total_paragraphs,
            "issues": issues[:20],  # Limit to first 20 issues
            "issue_count": len(issues),
            "missing_bos_count": missing_bos,
            "missing_eos_count": missing_eos,
            "reference_patterns_count": reference_patterns,
            "box_characters_count": box_characters,
            "sample_size": sample_size if sample_size > 0 else "all"
        }
        
    except Exception as e:
        logger.error(f"Error verifying preprocessed file: {e}")
        return {
            "quality": "error",
            "error": str(e),
            "total_checked": checked_lines,
            "issues": [f"Error during verification: {str(e)}"]
        }


def validate_bos_eos_markers(file_path: Path, sample_size: int = 1000) -> Dict[str, Any]:
    """Validate that all paragraphs have BOS/EOS markers.
    
    Args:
        file_path: Path to preprocessed file
        sample_size: Number of lines to check (0 = check all)
        
    Returns:
        Dictionary with validation results
    """
    valid_count = 0
    invalid_count = 0
    checked_lines = 0
    
    if not file_path.exists():
        return {
            "valid": False,
            "error": "File not found",
            "valid_count": 0,
            "invalid_count": 0
        }
    
    try:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                checked_lines += 1
                
                if line.startswith("[BOS]") and line.endswith("[EOS]"):
                    valid_count += 1
                else:
                    invalid_count += 1
                
                if sample_size > 0 and checked_lines >= sample_size:
                    break
        
        is_valid = invalid_count == 0
        return {
            "valid": is_valid,
            "valid_count": valid_count,
            "invalid_count": invalid_count,
            "total_checked": checked_lines,
            "validation_rate": round((valid_count / checked_lines * 100), 2) if checked_lines > 0 else 0
        }
        
    except Exception as e:
        logger.error(f"Error validating BOS/EOS markers: {e}")
        return {
            "valid": False,
            "error": str(e),
            "valid_count": valid_count,
            "invalid_count": invalid_count
        }
