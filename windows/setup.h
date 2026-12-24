#ifndef KOTOHA_SETUP_H
#define KOTOHA_SETUP_H

#define KT_WINDOW L"KotohaIme"

// Copies the files next to this program into Program Files and registers the
// input method. Both ask for administrator rights and report in a message box.
int setup_install(void);
int setup_uninstall(void);

#endif
