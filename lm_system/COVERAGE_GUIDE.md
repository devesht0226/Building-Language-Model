# 📊 Test Coverage Guide (Issue #13)

## 🎯 Overview

This project uses **pytest-cov** for test coverage analysis. This guide explains how to use the coverage system.

---

## 🚀 Quick Start

### **Run Coverage (Windows):**
```bash
run_coverage.bat
```

### **Run Coverage (Linux/Mac):**
```bash
chmod +x run_coverage.sh
./run_coverage.sh
```

### **Run Coverage (Manual):**
```bash
pytest --cov=src --cov-report=html --cov-report=term-missing
```

---

## 📋 Coverage Commands

### **Basic Coverage:**
```bash
pytest --cov=src
```

### **With HTML Report:**
```bash
pytest --cov=src --cov-report=html
```

### **With Terminal Report:**
```bash
pytest --cov=src --cov-report=term
```

### **With Missing Lines:**
```bash
pytest --cov=src --cov-report=term-missing
```

### **All Reports:**
```bash
pytest --cov=src --cov-report=html --cov-report=term-missing --cov-report=term
```

---

## 📊 Viewing Coverage Reports

### **HTML Report:**
1. Run coverage with `--cov-report=html`
2. Open `htmlcov/index.html` in your browser
3. Navigate through modules to see line-by-line coverage

### **Terminal Report:**
- Shows coverage percentage per module
- Displays after test run completes
- Includes missing lines if `--cov-report=term-missing` is used

---

## ⚙️ Configuration

### **Location:**
Coverage settings are in `pyproject.toml` under:
- `[tool.coverage.run]` - Coverage run settings
- `[tool.coverage.report]` - Report settings
- `[tool.coverage.html]` - HTML report settings

### **Current Settings:**

**Source Code:**
- `src/` - All source code is included

**Excluded:**
- `*/tests/*` - Test files
- `*/venv/*` - Virtual environment
- `*/__pycache__/*` - Python cache
- `*/generated/*` - Generated files
- `*/htmlcov/*` - Coverage reports
- `*/dist/*` - Distribution files
- `*/build/*` - Build files

**Excluded Lines:**
- `pragma: no cover` - Explicitly excluded
- `def __repr__` - Repr methods
- `raise AssertionError` - Assertions
- `raise NotImplementedError` - Not implemented
- `if __name__ == .__main__.:` - Main blocks
- `if TYPE_CHECKING:` - Type checking blocks
- `@abstractmethod` - Abstract methods

---

## 📈 Understanding Coverage

### **Coverage Percentage:**
- **100%** - All lines executed
- **80-99%** - Good coverage
- **50-79%** - Moderate coverage
- **<50%** - Low coverage (needs improvement)

### **What Coverage Shows:**
- **Lines executed** during tests
- **Lines not executed** (missing coverage)
- **Branch coverage** (if enabled)
- **Function coverage** (if enabled)

---

## 🎯 Best Practices

### **1. Aim for High Coverage:**
- Target: **80%+** overall coverage
- Critical modules: **90%+** coverage
- Test files: **100%** coverage

### **2. Focus on Important Code:**
- Core functionality
- Business logic
- Error handling
- Edge cases

### **3. Don't Obsess Over 100%:**
- Some code is hard to test
- Some code doesn't need testing
- Focus on meaningful coverage

### **4. Regular Coverage Checks:**
- Run coverage before commits
- Check coverage in CI/CD
- Monitor coverage trends

---

## 🔧 Advanced Usage

### **Coverage Thresholds:**
Add to `pyproject.toml`:
```toml
[tool.coverage.report]
fail_under = 80  # Fail if coverage < 80%
```

### **Coverage for Specific Modules:**
```bash
pytest --cov=src/lm_system/models --cov-report=html
```

### **Coverage with Branch Coverage:**
```bash
pytest --cov=src --cov-branch --cov-report=html
```

### **Coverage for Specific Tests:**
```bash
pytest tests/test_decoding.py --cov=src/lm_system/processing/decoding --cov-report=html
```

---

## 📝 Coverage Reports Location

### **HTML Reports:**
- Location: `htmlcov/index.html`
- Auto-generated on each run
- Interactive, line-by-line view

### **Terminal Reports:**
- Displayed after test run
- Shows summary and per-module coverage

---

## 🐛 Troubleshooting

### **Issue: Coverage not showing**
**Solution:**
- Ensure `pytest-cov` is installed: `pip install pytest-cov`
- Check source path in `pyproject.toml`
- Verify tests are running: `pytest -v`

### **Issue: Wrong coverage percentage**
**Solution:**
- Check excluded paths in `pyproject.toml`
- Verify source path is correct
- Check for excluded lines

### **Issue: HTML report not generated**
**Solution:**
- Ensure `--cov-report=html` is used
- Check `htmlcov/` directory exists
- Verify write permissions

---

## 📚 Additional Resources

- **pytest-cov Documentation:** https://pytest-cov.readthedocs.io/
- **coverage.py Documentation:** https://coverage.readthedocs.io/
- **pytest Documentation:** https://docs.pytest.org/

---

## ✅ Summary

**Quick Commands:**
- Run coverage: `pytest --cov=src --cov-report=html --cov-report=term-missing`
- View HTML: Open `htmlcov/index.html`
- Check terminal: Coverage shown after test run

**Configuration:**
- Settings in `pyproject.toml`
- Source: `src/`
- Reports: `htmlcov/`

**Best Practice:**
- Run coverage regularly
- Aim for 80%+ coverage
- Focus on important code

---

*Issue #13: Test Coverage and Analysis - Complete Implementation*

