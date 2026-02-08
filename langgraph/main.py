#!/usr/bin/env python3
"""
简化版LangGraph Git分支创建智能体
核心功能：自然语言 → 语义理解 → 创建Git分支
"""

import os
import sys
import json
import re
from typing import Dict, Any
from pathlib import Path
from dotenv import load_dotenv
from git import Repo

# LangGraph相关导入
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# Pydantic模型
from pydantic import BaseModel, Field

# 加载环境变量
load_dotenv()


# ============================================================================
# 状态定义
# ============================================================================

class GitAgentState(BaseModel):
    """智能体状态"""
    user_input: str = Field(default="", description="用户输入")
    branch_name: str = Field(default="", description="生成的分支名称")
    error: str = Field(default="", description="错误信息")
    success: bool = Field(default=False, description="是否成功")

    class Config:
        extra = "forbid"  # 禁止额外字段


# ============================================================================
# 核心组件
# ============================================================================

class SimpleGitAgent:
    """简化版Git分支创建智能体"""

    def __init__(self, repo_path="."):
        """
        初始化智能体

        Args:
            repo_path: Git仓库路径
        """
        # 检查API密钥
        api_key = os.getenv("DEEPSEEK_API_KEY")
        repo_path=os.getenv("GIT_REPO_PATH")
        if not api_key:
            raise ValueError("请设置DEEPSEEK_API_KEY环境变量")

        # 初始化大模型
        self.llm = ChatOpenAI(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            temperature=0.3,
            openai_api_key=api_key,
            openai_api_base=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        )

        # 初始化Git仓库
        try:
            self.repo = Repo(repo_path)
            print(f"✅ 连接到Git仓库: {Path(repo_path).resolve()}")
        except Exception as e:
            raise ValueError(f"无法连接Git仓库: {str(e)}")

        # 构建工作流
        self._build_workflow()

    def _build_workflow(self):
        """构建LangGraph工作流"""
        # 创建状态图
        workflow = StateGraph(GitAgentState)

        # 添加节点
        workflow.add_node("analyze", self._analyze_node)
        workflow.add_node("create", self._create_node)

        # 设置工作流
        workflow.set_entry_point("analyze")
        workflow.add_edge("analyze", "create")
        workflow.add_edge("create", END)

        # 编译
        self.app = workflow.compile()

    def _analyze_node(self, state: GitAgentState) -> GitAgentState:
        """分析节点：理解用户意图，生成分支名称"""
        print("🔍 分析用户意图...")

        if not state.user_input:
            return GitAgentState(
                user_input="",
                branch_name="",
                error="输入不能为空",
                success=False
            )

        try:
            # 定义提示词
            prompt = ChatPromptTemplate.from_messages([
                ("system", """你是一个Git助手，负责根据任务描述生成分支名称。

规则：
1. 只返回分支名称，不要有其他内容
2. 分支名不能包含空格"""),
                ("human", "任务描述: {description}")
            ])

            # 调用大模型
            chain = prompt | self.llm
            response = chain.invoke({"description": state.user_input})

            # 获取原始分支名称
            raw_name = response.content.strip()
            print(f"   原始建议: {raw_name}")

            # 清理分支名称
            branch_name = self._clean_branch_name(raw_name)
            print(f"   清理后: {branch_name}")

            # 确保名称唯一
            final_name = self._ensure_unique_name(branch_name)
            if final_name != branch_name:
                print(f"   调整后: {final_name}")

            # 返回新状态
            return GitAgentState(
                user_input=state.user_input,
                branch_name=final_name,
                error="",
                success=True
            )

        except Exception as e:
            print(f"❌ 分析失败: {str(e)}")
            return GitAgentState(
                user_input=state.user_input,
                branch_name="feature/error",
                error=f"分析失败: {str(e)}",
                success=False
            )

    def _create_node(self, state: GitAgentState) -> GitAgentState:
        """创建节点：执行Git分支创建"""
        print(f"🛠️  创建分支: {state.branch_name}")

        if not state.branch_name or state.branch_name == "feature/error":
            return GitAgentState(
                user_input=state.user_input,
                branch_name="",
                error="无效的分支名称",
                success=False
            )

        try:
            # 检查是否已存在
            existing_branches = [str(b) for b in self.repo.branches]
            if state.branch_name in existing_branches:
                return GitAgentState(
                    user_input=state.user_input,
                    branch_name=state.branch_name,
                    error=f"分支已存在: {state.branch_name}",
                    success=False
                )

            # 创建分支
            self.repo.create_head(state.branch_name)
            print(f"✅ 分支创建成功")

            # 显示当前分支信息
            current_branch = self.repo.active_branch
            print(f"   当前分支: {current_branch}")
            print(f"   要切换到新分支: git checkout {state.branch_name}")

            return GitAgentState(
                user_input=state.user_input,
                branch_name=state.branch_name,
                error="",
                success=True
            )

        except Exception as e:
            print(f"❌ 创建分支失败: {str(e)}")
            return GitAgentState(
                user_input=state.user_input,
                branch_name=state.branch_name,
                error=f"创建失败: {str(e)}",
                success=False
            )

    def _clean_branch_name(self, raw_name: str) -> str:
        """清理分支名称"""
        if not raw_name:
            return "feature/unnamed"

        # 移除可能的问题字符
        cleaned = re.sub(r'["\'：:;]', '', raw_name)

        # 替换空格和特殊字符
        cleaned = re.sub(r'\s+', '-', cleaned)
        cleaned = re.sub(r'[^a-zA-Z0-9\-_/]', '', cleaned)

        # 确保小写
        cleaned = cleaned.lower()

        # 移除多余的斜杠
        cleaned = re.sub(r'/+', '/', cleaned)
        cleaned = cleaned.strip('/')

        return cleaned

    def _ensure_unique_name(self, branch_name: str) -> str:
        """确保分支名称唯一"""
        try:
            existing_branches = [str(b) for b in self.repo.branches]

            if branch_name not in existing_branches:
                return branch_name

            # 如果已存在，添加数字后缀
            import hashlib
            import time

            # 尝试数字后缀
            for i in range(1, 10):
                candidate = f"{branch_name}-{i}"
                if candidate not in existing_branches:
                    return candidate

            # 如果还是冲突，使用哈希值
            timestamp = int(time.time())
            hash_str = hashlib.md5(f"{branch_name}-{timestamp}".encode()).hexdigest()[:6]
            return f"{branch_name}-{hash_str}"

        except:
            return branch_name

    def run(self, user_input: str) -> Dict[str, Any]:
        """
        运行智能体

        Args:
            user_input: 用户自然语言描述

        Returns:
            执行结果
        """
        print("=" * 50)
        print(f"🎯 任务: {user_input}")
        print("=" * 50)

        # 初始状态
        initial_state = GitAgentState(
            user_input=user_input,
            branch_name="",
            error="",
            success=False
        )

        try:
            # 执行工作流
            final_state = self.app.invoke(initial_state)

            # 显示结果
            print("\n" + "=" * 50)
            if final_state.success:
                print(f"✅ 成功创建分支: {final_state.branch_name}")
            else:
                print(f"❌ 失败: {final_state.error}")

            # 返回字典格式
            return final_state.dict()

        except Exception as e:
            print(f"❌ 执行失败: {str(e)}")
            return {
                "user_input": user_input,
                "branch_name": "",
                "error": f"执行失败: {str(e)}",
                "success": False
            }


# ============================================================================
# 命令行接口
# ============================================================================

def main():
    """主函数"""
    import argparse

    # 检查环境变量
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("❌ 错误: 请设置DEEPSEEK_API_KEY环境变量")
        print("   创建.env文件并添加: DEEPSEEK_API_KEY=your_key")
        return

    # 解析参数
    parser = argparse.ArgumentParser(description="智能Git分支创建器")
    parser.add_argument("description", help="任务描述")
    parser.add_argument("--repo", default=".", help="Git仓库路径")

    args = parser.parse_args()

    # 运行智能体
    try:
        agent = SimpleGitAgent(args.repo)
        result = agent.run(args.description)

        # 设置退出码
        exit_code = 0 if result["success"] else 1
        sys.exit(exit_code)

    except Exception as e:
        print(f"❌ 错误: {str(e)}")
        sys.exit(1)


def interactive_mode():
    """交互模式"""
    print("🤖 智能Git分支创建器")
    print("=" * 50)
    print("示例输入:")
    print("  • 开发用户登录功能")
    print("  • 修复图片上传问题")
    print("  • 优化性能")
    print()

    # 获取仓库路径
    repo_path = os.getenv("GIT_REPO_PATH")

    try:
        agent = SimpleGitAgent(repo_path)
    except Exception as e:
        print(f"❌ 初始化失败: {str(e)}")
        return

    while True:
        print("\n" + "-" * 50)
        user_input = input("请输入任务描述（输入q退出）: ").strip()

        if user_input.lower() in ['q', 'quit', 'exit']:
            print("👋 再见！")
            break

        if not user_input:
            print("⚠️  输入不能为空")
            continue

        # 执行
        agent.run(user_input)


# ============================================================================
# 脚本入口
# ============================================================================

if __name__ == "__main__":
    # 如果没有参数，进入交互模式
    if len(sys.argv) == 1:
        interactive_mode()
    else:
        main()