"""
Test script to verify the enhanced system works.
"""

import sys
import os

def test_imports():
    """Test if all modules can be imported."""
    print("Testing imports...")
    
    modules = [
        'gnn_integration',
        'enhanced_environment',
        'enhanced_training',
        'evaluation_visualization',
        'main_enhanced_system'
    ]
    
    failed = []
    for module in modules:
        try:
            __import__(module)
            print(f"  ✓ {module}")
        except ImportError as e:
            print(f"  ✗ {module}: {e}")
            failed.append(module)
    
    return len(failed) == 0

def test_basic_functionality():
    """Test basic system functionality."""
    print("\nTesting basic functionality...")
    
    try:
        from main_enhanced_system import EnhancedBikeSharingSystem
        system = EnhancedBikeSharingSystem()
        print("  ✓ System initialization")
        
        # Test GNN setup
        system.setup_gnn()
        print("  ✓ GNN setup")
        
        # Test environment
        system.setup_environment()
        print("  ✓ Environment setup")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

def main():
    print("=" * 60)
    print("Enhanced Bike Sharing System - Test Suite")
    print("=" * 60)
    
    # Run tests
    import_ok = test_imports()
    func_ok = test_basic_functionality() if import_ok else False
    
    print("\n" + "=" * 60)
    if import_ok and func_ok:
        print("✓ All tests passed! System is ready.")
        print("\nYou can now run:")
        print("  python main_enhanced_system.py --mode full")
    else:
        print("✗ Some tests failed. Please check the errors above.")
    print("=" * 60)
    
    return 0 if (import_ok and func_ok) else 1

if __name__ == "__main__":
    sys.exit(main())
