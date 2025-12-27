#!/bin/bash
# Monitor training progress

echo "=== Training Progress Monitor ==="
echo ""

# Check if training is running
if pgrep -f "quick_retrain.sh" > /dev/null || pgrep -f "train.py" > /dev/null; then
    echo "✓ Training is RUNNING"
    echo ""
    
    # Show recent progress
    echo "Recent Progress:"
    echo "----------------"
    tail -30 training_log.txt | grep -E "(Epoch|Loss|BLEU|Training|Evaluating|Fine-tuning)" | tail -15
    
    echo ""
    echo "Latest Lines:"
    echo "-------------"
    tail -5 training_log.txt
    
else
    echo "✗ Training is NOT running"
    echo ""
    echo "Last 20 lines of log:"
    echo "--------------------"
    tail -20 training_log.txt
fi

echo ""
echo "=== Model Files ==="
ls -lh *.pt 2>/dev/null | grep -E "(improved|t5)" | awk '{print $9, $5}'

echo ""
echo "=== To check full log ==="
echo "tail -f training_log.txt"
