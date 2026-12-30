#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright 2024, 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
#
# SPDX-License-Identifier: Apache-2.0
#
"""Check a proposed or committed message for a DCO sign-off."""
import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("SignedOff Checker")


class SignedOffByChecker:
    """
    A class that checks if a patch has been signed-off.

    Parameters
    ----------
    dir : 'str' (optional)
        the directory to run the checker on and check the latest patch
        Default: .
    """

    def __init__(self, dir=".") -> None:
        self.dir = os.path.abspath(dir)
        logger.debug(f"SignedOffBy checker is set up to run on {self.dir}")

    def get_commit_message(self, commit_msg_file=None) -> bytes:
        """Read the proposed message from Git's hook file or the current HEAD."""
        if commit_msg_file is not None:
            return (Path(self.dir) / commit_msg_file).read_bytes()
        return subprocess.check_output(
            ["git", "show", "-s", "--format=%B", "HEAD"], cwd=self.dir
        )

    def validate_commit_message(self, message: bytes) -> None:
        """Normalise the message and require a non-empty sign-off after the subject."""
        cleaned = subprocess.check_output(
            ["git", "stripspace", "--strip-comments"], input=message, cwd=self.dir
        )
        # Review trailers can be separated from the sign-off by a blank line.
        if not any(
            line.startswith(b"Signed-off-by:") and line.partition(b":")[2].strip()
            for line in cleaned.splitlines()[1:]
        ):
            raise ValueError("Missing Signed-off-by line. Use git commit -s.")


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dir",
        "-d",
        help="Folder to execute the checker in. Default: .",
        type=str,
        default=".",
    )
    parser.add_argument(
        "--debug",
        "-D",
        help="Enable debug information. Default: False",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--commit-msg-file",
        help="Read the proposed Git commit message instead of HEAD.",
    )
    args = parser.parse_args()

    return args


def run_signedoff_checker(args):
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)
    logger.debug(f"Arguments passed: {str(args.__dict__)}")

    try:
        checker = SignedOffByChecker(args.dir)
        message = checker.get_commit_message(args.commit_msg_file)
        checker.validate_commit_message(message)
    except (subprocess.CalledProcessError, OSError, ValueError) as error:
        logger.error("Sign-off check failed: %s", error)
        return 1

    logger.info("Patch has been signed-off!")
    return 0


if __name__ == "__main__":
    sys.exit(run_signedoff_checker(parse_arguments()))
