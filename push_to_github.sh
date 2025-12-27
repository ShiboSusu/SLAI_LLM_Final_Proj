#!/bin/bash
# Quick script to push to GitHub
# Run this after creating the repository on GitHub

echo "========================================="
echo "Pushing NLP Translation Project to GitHub"
echo "========================================="
echo ""

# Check if repository exists on GitHub first
echo "⚠️  IMPORTANT: Before running this script:"
echo "1. Go to https://github.com/new"
echo "2. Create a repository named: SLAI_LLM_Final_Proj"
echo "3. DO NOT initialize with README or .gitignore"
echo "4. Then run this script"
echo ""
read -p "Have you created the repository on GitHub? (y/n) " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Please create the repository first, then run this script again."
    exit 1
fi

# Add remote
echo "Adding remote repository..."
git remote add origin https://github.com/ShiboSusu/SLAI_LLM_Final_Proj 2>/dev/null || git remote set-url origin https://github.com/ShiboSusu/SLAI_LLM_Final_Proj

# Rename branch to main
echo "Renaming branch to main..."
git branch -M main

# Push to GitHub
echo "Pushing to GitHub..."
echo ""
echo "⚠️  You may be prompted for GitHub credentials:"
echo "   Username: ShiboSusu"
echo "   Password: Use a Personal Access Token (not your GitHub password)"
echo "   Get token from: https://github.com/settings/tokens"
echo ""

git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "✅ Successfully pushed to GitHub!"
    echo "========================================="
    echo ""
    echo "View your repository at:"
    echo "https://github.com/ShiboSusu/SLAI_LLM_Final_Proj"
    echo ""
else
    echo ""
    echo "❌ Push failed. Please check:"
    echo "1. Repository exists on GitHub"
    echo "2. You have correct permissions"
    echo "3. Your authentication credentials are correct"
    echo ""
    echo "See GITHUB_SETUP.md for detailed instructions"
fi
